document.addEventListener('DOMContentLoaded', () => {
    const imageInput = document.getElementById('imageInput');
    const fileName = document.getElementById('fileName');
    const origImg = document.getElementById('origImg');
    const resultImg = document.getElementById('resultImg');
    const enhanceBtn = document.getElementById('enhanceBtn');
    const loader = document.getElementById('loader');

    // Sliders
    const bright = document.getElementById('brightness');
    const blur = document.getElementById('blur');
    const sharpen = document.getElementById('sharpen');
    
    // Values displays
    const brightVal = document.getElementById('brightVal');
    const blurVal = document.getElementById('blurVal');
    const sharpVal = document.getElementById('sharpVal');

    let currentFile = null;

    // Update slider values dynamically
    bright.addEventListener('input', (e) => brightVal.textContent = e.target.value);
    blur.addEventListener('input', (e) => blurVal.textContent = e.target.value);
    sharpen.addEventListener('input', (e) => sharpVal.textContent = e.target.value);

    // Handle Image Upload
    imageInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            currentFile = e.target.files[0];
            fileName.textContent = currentFile.name;
            
            // Show preview
            const reader = new FileReader();
            reader.onload = (e) => {
                origImg.src = e.target.result;
            };
            reader.readAsDataURL(currentFile);

            enhanceBtn.disabled = false;
            // Clear old result
            resultImg.src = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect fill='%23ffffff00' width='100' height='100'/></svg>";
        }
    });

    // Handle Enhance Request
    enhanceBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // UI state
        enhanceBtn.disabled = true;
        enhanceBtn.textContent = 'Processing...';
        loader.style.display = 'block';
        resultImg.style.opacity = '0.3';

        const formData = new FormData();
        formData.append('image', currentFile);
        formData.append('brightness', bright.value);
        formData.append('blur', blur.value);
        formData.append('sharpen', sharpen.value);

        try {
            const response = await fetch('/api/enhance', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.success) {
                // To avoid cache issues, append timestamp
                resultImg.src = data.resultUrl + "?t=" + new Date().getTime();
                resultImg.onload = () => {
                    resultImg.style.opacity = '1';
                    loader.style.display = 'none';
                };
            } else {
                alert('Enhancement failed: ' + (data.error || 'Unknown error'));
                loader.style.display = 'none';
                resultImg.style.opacity = '1';
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Server disconnected or enhancement error.');
            loader.style.display = 'none';
            resultImg.style.opacity = '1';
        } finally {
            enhanceBtn.disabled = false;
            enhanceBtn.textContent = 'Enhance in Parallel';
        }
    });
});
