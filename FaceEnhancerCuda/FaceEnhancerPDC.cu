#include <opencv2/opencv.hpp>
#include <omp.h>
#include <mpi.h>
#include <iostream>
#include <chrono>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace cv;
using namespace std;

// ── CUDA Kernel & Wrapper for Face Brightening ────────────────────────────────

__global__ void brightenKernel(uchar* d_faceData, int width, int height, int step, int brightnessBoost) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * step + x * 3;
        
        float valB = d_faceData[idx] * 1.2f + brightnessBoost;
        d_faceData[idx] = valB > 255 ? 255 : (valB < 0 ? 0 : valB);
        
        float valG = d_faceData[idx + 1] * 1.2f + brightnessBoost;
        d_faceData[idx + 1] = valG > 255 ? 255 : (valG < 0 ? 0 : valG);
        
        float valR = d_faceData[idx + 2] * 1.2f + brightnessBoost;
        d_faceData[idx + 2] = valR > 255 ? 255 : (valR < 0 ? 0 : valR);
    }
}

void brightenFace_CUDA(Mat& strip, Rect face, int brightnessBoost) {
    // Isolate the face region
    Mat faceROI = strip(face);
    
    // Clone to ensure continuous memory layout for CUDA transfer
    Mat faceCopy = faceROI.clone();
    size_t copySize = faceCopy.step * faceCopy.rows;
    
    uchar* d_faceData;
    cudaMalloc(&d_faceData, copySize);
    cudaMemcpy(d_faceData, faceCopy.data, copySize, cudaMemcpyHostToDevice);

    dim3 blockSize(16, 16);
    dim3 gridSize((faceCopy.cols + blockSize.x - 1) / blockSize.x, 
                  (faceCopy.rows + blockSize.y - 1) / blockSize.y);

    brightenKernel<<<gridSize, blockSize>>>(d_faceData, faceCopy.cols, faceCopy.rows, faceCopy.step, brightnessBoost);
    
    cudaDeviceSynchronize();
    cudaMemcpy(faceCopy.data, d_faceData, copySize, cudaMemcpyDeviceToHost);
    cudaFree(d_faceData);

    // Paste the CUDA-enhanced pixels back into the main strip
    faceCopy.copyTo(faceROI);
}

// ── OpenMP Enhancement Functions ──────────────────────────────────────────────

void sharpenFace_OMP(Mat& img, Rect face, int centerWeight) {
    float kernel[3][3] = { {0,-1,0},{-1,(float)centerWeight,-1},{0,-1,0} };
    Mat faceROI = img(face).clone();
    Mat result = img(face);
#pragma omp parallel for schedule(dynamic)
    for (int y = 1; y < faceROI.rows - 1; y++)
        for (int x = 1; x < faceROI.cols - 1; x++)
            for (int c = 0; c < 3; c++) {
                float sum = 0;
                for (int ky = -1; ky <= 1; ky++)
                    for (int kx = -1; kx <= 1; kx++)
                        sum += kernel[ky + 1][kx + 1] *
                        faceROI.at<Vec3b>(y + ky, x + kx)[c];
                result.at<Vec3b>(y, x)[c] = saturate_cast<uchar>(sum);
            }
}

void blurStrip_OMP(Mat& strip, int blurSize) {
    if (blurSize < 3) blurSize = 3;
    if (blurSize % 2 == 0) blurSize++;
    Mat blurred;
    GaussianBlur(strip, blurred, Size(blurSize, blurSize), 0);
#pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < strip.rows; y++)
        for (int x = 0; x < strip.cols; x++)
            strip.at<Vec3b>(y, x) = blurred.at<Vec3b>(y, x);
}

// ── MPI helpers ───────────────────────────────────────────────────────────────

void getStripRange(int rank, int numProcs, int totalRows, int& startRow, int& endRow) {
    int rowsPerProc = totalRows / numProcs;
    int remainder = totalRows % numProcs;
    startRow = rank * rowsPerProc + min(rank, remainder);
    endRow = startRow + rowsPerProc + (rank < remainder ? 1 : 0);
}

// ── MAIN ──────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, numProcs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    // Default parameters (Interactive Mode)
    bool headless = false;
    string inputPath = "C:\\Users\\Khizra Arif\\source\\repos\\FaceEnhancerPDC\\x64\\Debug\\test.jpg";
    string outputPath = "";
    int initBrightness = 30;
    int initBlur = 25;
    int initSharpen = 5;

    // Check for Command Line Arguments (from Web App)
    if (argc >= 6) {
        headless = true;
        inputPath = argv[1];
        outputPath = argv[2];
        initBrightness = atoi(argv[3]);
        initBlur = atoi(argv[4]);
        initSharpen = atoi(argv[5]);
    }

    // ── Shared info all processes need ────────────────────────────────────────
    int imgRows = 0, imgCols = 0;
    Rect face(0, 0, 0, 0);

    Mat fullImg;
    Mat displayImg;
    
    int guiParams[4] = { 1, initBrightness, initBlur, initSharpen };

    // ── MASTER: load image and detect face ────────────────────────────────────
    if (rank == 0) {
        fullImg = imread(inputPath);
        if (fullImg.empty()) {
            cout << "[Master] Error: Image not found at " << inputPath << "!\n";
            MPI_Abort(MPI_COMM_WORLD, -1);
        }

        // Smart Re-scaling for High-Res photos (fixes speed, blur scale, and detection)
        int max_dim = 1200;
        if (fullImg.cols > max_dim || fullImg.rows > max_dim) {
            double scale = (double)max_dim / max(fullImg.cols, fullImg.rows);
            resize(fullImg, fullImg, Size(), scale, scale, INTER_AREA);
        }

        CascadeClassifier faceCascade;
        // Use relative path for portability, assuming file is alongside exe or in PATH
        if (!faceCascade.load("haarcascade_frontalface_default.xml")) {
            // Absolute fallback to user's identifiable path if relative fails
            if (!faceCascade.load("C:\\Users\\Khizra Arif\\source\\repos\\FaceEnhancerPDC\\x64\\Debug\\haarcascade_frontalface_default.xml")) {
                cout << "[Master] Warning: Cascade not found! Continuing without face masking.\n";
            }
        }

        Mat gray;
        cvtColor(fullImg, gray, COLOR_BGR2GRAY);
        equalizeHist(gray, gray);

        vector<Rect> faces;
        // Increased minNeighbors to 7 and minSize to 150 to avoid false positives on background noise (forests/trees)
        faceCascade.detectMultiScale(gray, faces, 1.1, 7, 0, Size(150, 150));

        if (!faces.empty()) {
            // ALWAYS pick the LARGEST face (removes forest false-positives)
            sort(faces.begin(), faces.end(), [](const Rect& a, const Rect& b) {
                return (a.width * a.height) > (b.width * b.height);
            });
            face = faces[0];
        } else {
            cout << "[Master] Warning: Did not detect any Face!\n";
        }

        imgRows = fullImg.rows;
        imgCols = fullImg.cols;
        displayImg = fullImg.clone();

        if (!headless) {
            cout << "[Master] Interactive Mode Started\n";
            cout << "[Master] Image: " << imgCols << "x" << imgRows << "\n";
            cout << "[Master] Face : " << face << "\n";
            cout << "[Master] Procs: " << numProcs << "\n\n";
            
            namedWindow("MPI + OpenMP Face Enhancement", WINDOW_AUTOSIZE);
            createTrackbar("Brightness", "MPI + OpenMP Face Enhancement", &guiParams[1], 100);
            createTrackbar("Blur Size", "MPI + OpenMP Face Enhancement", &guiParams[2], 251);
            createTrackbar("Sharpen", "MPI + OpenMP Face Enhancement", &guiParams[3], 20);
        }
    }

    // ── Broadcast image dimensions and face rect to all processes ─────────────
    MPI_Bcast(&imgRows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&imgCols, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int faceData[4] = { face.x, face.y, face.width, face.height };
    MPI_Bcast(faceData, 4, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0)
        face = Rect(faceData[0], faceData[1], faceData[2], faceData[3]);

    int startRow, endRow;
    getStripRange(rank, numProcs, imgRows, startRow, endRow);
    int stripRows = endRow - startRow;

    if (rank == 0 && !headless) {
        cout << "[INFO] Interactive GUI loop started. Press ESC to exit.\n";
    }

    int bytesPerRow = imgCols * 3;
    int stripBytes = stripRows * bytesPerRow;

    vector<int> sendCounts(numProcs), displs(numProcs);
    for (int i = 0; i < numProcs; i++) {
        int s, e;
        getStripRange(i, numProcs, imgRows, s, e);
        sendCounts[i] = (e - s) * bytesPerRow;
        displs[i] = s * bytesPerRow;
    }

    vector<uchar> stripBuffer(stripBytes);
    
    // ── INTERACTIVE OR HEADLESS LOOP ──────────────────────────────────────────────────
    while (true) {
        MPI_Bcast(guiParams, 4, MPI_INT, 0, MPI_COMM_WORLD);
        int running = guiParams[0];
        if (!running) break;
        
        int brightness = guiParams[1];
        int blurSize = guiParams[2];
        if (blurSize < 3) blurSize = 3;
        if (blurSize % 2 == 0) blurSize++; 
        int sharpen = guiParams[3];

        MPI_Scatterv(
            rank == 0 ? fullImg.data : nullptr,
            sendCounts.data(), displs.data(), MPI_UNSIGNED_CHAR,
            stripBuffer.data(), stripBytes, MPI_UNSIGNED_CHAR,
            0, MPI_COMM_WORLD
        );

        Mat strip(stripRows, imgCols, CV_8UC3, stripBuffer.data());

        double startTime = MPI_Wtime();

        // 1. Identify and save the sharp, high-res face pixels before blurring!
        Mat originalFaceRegion;
        Rect localFace;
        bool hasFaceInStrip = false;
        
        if (face.width > 0 && face.y < endRow && face.y + face.height > startRow) {
            hasFaceInStrip = true;
            int localFaceY = max(face.y, startRow) - startRow;
            int localFaceBottom = min(face.y + face.height, endRow) - startRow;
            localFace = Rect(face.x, localFaceY, face.width, localFaceBottom - localFaceY);
            
            originalFaceRegion = strip(localFace).clone(); // MUST clone to prevent reference overwriting
        }

        // 2. Blur the ENTIRE STRIP (Background + Face) utilizing OpenMP
        blurStrip_OMP(strip, blurSize);

        // 3. If there is a face in this strip, paste the sharp face back exactly where it was!
        if (hasFaceInStrip) {
            originalFaceRegion.copyTo(strip(localFace));

            // Now safely apply enhancements exclusively to the high-res face pixels
            // 4. Brighten the face utilizing NATIVE CUDA ACCELERATION
            brightenFace_CUDA(strip, localFace, brightness);

            // 5. Sharpen the face utilizing NATIVE OpenMP THREADS
            sharpenFace_OMP(strip, localFace, sharpen);
        }

        double endTime = MPI_Wtime();
        double localTime = endTime - startTime;

        double maxTime = 0;
        MPI_Reduce(&localTime, &maxTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        MPI_Gatherv(
            stripBuffer.data(), stripBytes, MPI_UNSIGNED_CHAR,
            rank == 0 ? displayImg.data : nullptr,
            sendCounts.data(), displs.data(), MPI_UNSIGNED_CHAR,
            0, MPI_COMM_WORLD
        );

        if (rank == 0) {
            Mat displayWithRect = displayImg.clone();
            if (face.width > 0) {
                rectangle(displayWithRect, face, Scalar(0, 255, 0), 2);
            }

            if (headless) {
                // In headless mode, simply write the processed image and prepare to exit
                imwrite(outputPath, displayWithRect);
                guiParams[0] = 0; // Broadcast 0 on next loop to gracefully trigger MPI_Finalize
                cout << "[Master] Headless mode: Image processed (" << numProcs << " procs in " << maxTime*1000 << "ms) and saved to " << outputPath << "\n";
            } else {
                Mat display;
                double scale = 900.0 / fullImg.cols;
                resize(displayWithRect, display, Size(), scale, scale);
                
                putText(display, cv::format("MPI+OMP+CUDA %d procs %.1f ms | ESC to exit", numProcs, maxTime * 1000),
                    Point(20, 40), FONT_HERSHEY_SIMPLEX,
                    1.0, Scalar(0, 255, 0), 2);

                imshow("MPI + OpenMP Face Enhancement", display);
                char c = (char)waitKey(30);
                if (c == 27) { 
                    guiParams[0] = 0; 
                }
            }
        }
    }

    if (rank == 0 && !headless) {
        destroyAllWindows();
    }

    MPI_Finalize();
    return 0;
}
