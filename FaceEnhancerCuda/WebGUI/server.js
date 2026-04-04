const express = require('express');
const multer  = require('multer');
const { exec } = require('child_process');
const path = require('path');
const fs = require('fs');

const app = express();
const port = 3000;

// Directories setup
['uploads', 'outputs'].forEach(dir => {
    if (!fs.existsSync(dir)){
        fs.mkdirSync(dir);
    }
});

const storage = multer.diskStorage({
    destination: (req, file, cb) => cb(null, 'uploads/'),
    filename: (req, file, cb) => cb(null, 'input-' + Date.now() + path.extname(file.originalname))
});
const upload = multer({ storage: storage });

app.use(express.static('public'));
app.use('/outputs', express.static('outputs'));

app.post('/api/enhance', upload.single('image'), (req, res) => {
    if (!req.file) {
        return res.status(400).json({ error: 'No image uploaded.' });
    }

    const brightness = parseInt(req.body.brightness) || 30;
    const blur = parseInt(req.body.blur) || 25;
    const sharpen = parseInt(req.body.sharpen) || 5;

    const inputPath = path.resolve(req.file.path);
    const outputFilename = 'output-' + Date.now() + '.jpg';
    const outputPath = path.resolve('outputs', outputFilename);
    const exeDir = path.resolve('..', 'x64', 'Debug');
    const exePath = path.resolve(exeDir, 'FaceEnhancerCuda.exe');

    // Make sure mpiexec executes silently
    const command = `mpiexec -n 4 "${exePath}" "${inputPath}" "${outputPath}" ${brightness} ${blur} ${sharpen}`;

    console.log(`Starting MPI parallel execution... ${command}`);
    exec(command, { cwd: exeDir }, (error, stdout, stderr) => {
        if (error) {
            console.error(`EXEC ERROR: ${error}`);
            return res.status(500).json({ error: 'Parallel processing failed.' });
        }
        
        if (fs.existsSync(outputPath)) {
            console.log(`Enhancement finished successfully.`);
            res.json({ 
                success: true, 
                resultUrl: `/outputs/${outputFilename}`,
                stdout: stdout
            });
        } else {
            res.status(500).json({ error: 'Output missing.' });
        }
    });
});

app.listen(port, () => {
    console.log(`PDC WebGUI Server running at http://localhost:${port}`);
});
