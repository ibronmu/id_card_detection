document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('uploadForm');
    const fileInput = document.getElementById('fileInput');
    const resultSection = document.getElementById('resultSection');
    const resultContent = document.getElementById('resultContent');
    const loadingSection = document.getElementById('loadingSection');
    
    const cameraBtn = document.getElementById('cameraBtn');
    const cameraPreview = document.getElementById('cameraPreview');
    const video = document.getElementById('video');
    const captureBtn = document.getElementById('captureBtn');
    const canvas = document.getElementById('canvas');

    let stream = null;



        cameraBtn.addEventListener('click', async function() {
            cameraPreview.style.display = 'block';
            canvas.style.display = 'none';
            try {
                if (!stream) {
                    stream = await navigator.mediaDevices.getUserMedia({ video: true });
                    video.srcObject = stream;
                    await video.play();
                }
            } catch (err) {
                alert('Camera access denied or not available. Please check your browser settings.');
                cameraPreview.style.display = 'none';
            }
        });

        captureBtn.addEventListener('click', async function() {
            if (video.readyState === video.HAVE_ENOUGH_DATA) {
                canvas.style.display = 'block';
                const ctx = canvas.getContext('2d');
                ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
                // Stop the stream after capture
                if (stream) {
                    stream.getTracks().forEach(track => track.stop());
                    stream = null;
                }
                cameraPreview.style.display = 'none';

                // Convert canvas to blob and send to backend
                canvas.toBlob(async function(blob) {
                    const formData = new FormData();
                    formData.append('file', blob, 'captured_id.jpg');
                    loadingSection.style.display = 'block';
                    resultSection.style.display = 'none';
                    try {
                        const response = await fetch('/analyze', {
                            method: 'POST',
                            body: formData
                        });
                        const result = await response.json();
                        loadingSection.style.display = 'none';
                        if (response.ok) {
                            displayResult(result);
                            resultSection.style.display = 'block';
                        } else {
                            displayError(result.error || 'An error occurred');
                            resultSection.style.display = 'block';
                        }
                    } catch (error) {
                        loadingSection.style.display = 'none';
                        displayError('Network error. Please try again.');
                        resultSection.style.display = 'block';
                    }
                }, 'image/jpeg');
            } else {
                alert('Camera is not ready. Please try again.');
            }
        });

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const file = fileInput.files[0];
        if (!file) {
            alert('Please select a file or use camera capture');
            return;
        }
        
        // Show loading, hide previous results
        loadingSection.style.display = 'block';
        resultSection.style.display = 'none';
        
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            
            // Hide loading
            loadingSection.style.display = 'none';
            
            if (response.ok) {
                displayResult(result);
                resultSection.style.display = 'block';
            } else {
                displayError(result.error || 'An error occurred');
                resultSection.style.display = 'block';
            }
        } catch (error) {
            loadingSection.style.display = 'none';
            displayError('Network error. Please try again.');
            resultSection.style.display = 'block';
        }
    });
    
    function displayResult(result) {
        const confidencePercent = (result.confidence * 100).toFixed(2);
        const fraudScorePercent = (result.fraud_score * 100).toFixed(2);

        // Create feature analysis HTML
        let featuresHtml = '<div class="feature-analysis"><h4>Feature Analysis:</h4>';
        if (result.feature_analysis) {
            for (const [feature, value] of Object.entries(result.feature_analysis)) {
                const percent = (value * 100).toFixed(1);
                const featureName = feature.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                featuresHtml += `
                    <div class="feature-item">
                        <span>${featureName}:</span>
                        <span>${percent}%</span>
                    </div>
                `;
            }
        }
        featuresHtml += '</div>';

        resultContent.innerHTML = `
            <div class="prediction-result">
                <h3>Final Verdict: ${result.verdict}</h3>
            </div>
            <div class="prediction-result">
                <strong>Model Confidence:</strong> ${confidencePercent}%
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill" style="width: ${confidencePercent}%"></div>
            </div>
            <div class="prediction-result">
                <strong>Fraud Score:</strong> ${fraudScorePercent}%
            </div>
            ${featuresHtml}
        `;
    }
    
    function displayError(error) {
        resultContent.innerHTML = `
            <div class="error" style="color: #e74c3c;">
                <strong>Error:</strong> ${error}
            </div>
        `;
    }
    
    // Update file input label
    fileInput.addEventListener('change', function() {
        const fileName = this.files[0] ? this.files[0].name : 'Choose ID Image';
        document.querySelector('.file-label').textContent = fileName;
    });
});