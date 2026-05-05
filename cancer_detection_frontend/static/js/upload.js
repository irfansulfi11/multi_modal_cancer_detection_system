/* Cancer Detection System - Upload Page JavaScript - Debugged Version */

let uploadedPdfFile = null;
let uploadedImageFile = null;

function initializeUpload() {
    console.log('=== INITIALIZING UPLOAD FUNCTIONALITY ===');
    
    // Check if all required elements exist
    const requiredElements = {
        'pdfUploadZone': document.getElementById('pdfUploadZone'),
        'pdfFileInput': document.getElementById('pdfFileInput'),
        'imageUploadZone': document.getElementById('imageUploadZone'),
        'imageFileInput': document.getElementById('imageFileInput'),
        'analyzeBtn': document.getElementById('analyzeBtn')
    };
    
    console.log('Required elements check:', requiredElements);
    
    // Mode selection cards
    const modeCards = document.querySelectorAll('.mode-card');
    console.log(`Found ${modeCards.length} mode cards`);
    
    modeCards.forEach(card => {
        card.addEventListener('click', function() {
            console.log('Mode card clicked:', this.dataset.mode);
            document.querySelectorAll('.mode-card').forEach(c => c.classList.remove('active'));
            this.classList.add('active');
            updateAnalysisMode(this.dataset.mode);
        });
    });

    // Manual entry toggle
    const toggleButton = document.getElementById('toggleManualEntry');
    if (toggleButton) {
        console.log('Manual entry toggle button found');
        toggleButton.addEventListener('click', function(e) {
            e.preventDefault();
            console.log('Toggle manual entry clicked');
            const section = document.getElementById('manualEntrySection');
            const inputs = section.querySelectorAll('input[type="number"]');

            if (section.classList.contains('d-none')) {
                section.classList.remove('d-none');
                this.innerHTML = '<i class="fas fa-eye-slash me-1"></i>Hide Entry';
                inputs.forEach(input => input.disabled = false);
                console.log('Manual entry section shown, inputs enabled');
            } else {
                section.classList.add('d-none');
                this.innerHTML = '<i class="fas fa-edit me-1"></i>Enter Values';
                inputs.forEach(input => input.disabled = true);
                console.log('Manual entry section hidden, inputs disabled');
            }
            
            updateAnalyzeButton();
            updateStepIndicator();
        });
    }

    // Setup file uploads
    setupFileUpload();
    
    // Setup manual entry listeners
    setupManualEntryListeners();

    // Analyze button
    const analyzeBtn = document.getElementById('analyzeBtn');
    if (analyzeBtn) {
        console.log('Analyze button found');
        analyzeBtn.addEventListener('click', startAnalysis);
    }

    // Default to CBC mode
    const cbcMode = document.querySelector('[data-mode="cbc"]');
    if (cbcMode) {
        console.log('Setting default CBC mode');
        cbcMode.click();
    }

    updateAnalyzeButton();
    updateStepIndicator();
    
    console.log('=== INITIALIZATION COMPLETE ===');
}

function setupFileUpload() {
    console.log('=== SETTING UP FILE UPLOAD ===');
    
    const pdfZone = document.getElementById('pdfUploadZone');
    const pdfInput = document.getElementById('pdfFileInput');
    const imageZone = document.getElementById('imageUploadZone');
    const imageInput = document.getElementById('imageFileInput');

    // PDF Upload Setup
    if (pdfZone && pdfInput) {
        console.log('PDF upload elements found');
        
        // Method 1: Direct click on zone
        pdfZone.addEventListener('click', function(e) {
            console.log('PDF zone clicked', e.target);
            // Don't trigger if clicking the button itself
            if (e.target.tagName !== 'BUTTON' && !e.target.closest('button')) {
                console.log('Triggering PDF file input click');
                pdfInput.click();
            }
        });
        
        // Method 2: File input change
        pdfInput.addEventListener('change', function(e) {
            console.log('PDF input changed, files:', e.target.files);
            if (e.target.files && e.target.files.length > 0) {
                processFile(e.target.files[0], 'pdf');
            }
        });
        
        // Drag and drop
        pdfZone.addEventListener('dragover', function(e) {
            e.preventDefault();
            e.stopPropagation();
            pdfZone.classList.add('dragover');
            console.log('PDF drag over');
        });
        
        pdfZone.addEventListener('dragleave', function(e) {
            e.preventDefault();
            e.stopPropagation();
            pdfZone.classList.remove('dragover');
            console.log('PDF drag leave');
        });
        
        pdfZone.addEventListener('drop', function(e) {
            e.preventDefault();
            e.stopPropagation();
            pdfZone.classList.remove('dragover');
            console.log('PDF dropped, files:', e.dataTransfer.files);
            if (e.dataTransfer.files.length > 0) {
                processFile(e.dataTransfer.files[0], 'pdf');
            }
        });
    } else {
        console.error('PDF upload elements NOT found!');
    }

    // Image Upload Setup
    if (imageZone && imageInput) {
        console.log('Image upload elements found');
        
        // Method 1: Direct click on zone
        imageZone.addEventListener('click', function(e) {
            console.log('Image zone clicked', e.target);
            if (e.target.tagName !== 'BUTTON' && !e.target.closest('button')) {
                console.log('Triggering image file input click');
                imageInput.click();
            }
        });
        
        // Method 2: File input change
        imageInput.addEventListener('change', function(e) {
            console.log('Image input changed, files:', e.target.files);
            if (e.target.files && e.target.files.length > 0) {
                processFile(e.target.files[0], 'image');
            }
        });
        
        // Drag and drop
        imageZone.addEventListener('dragover', function(e) {
            e.preventDefault();
            e.stopPropagation();
            imageZone.classList.add('dragover');
            console.log('Image drag over');
        });
        
        imageZone.addEventListener('dragleave', function(e) {
            e.preventDefault();
            e.stopPropagation();
            imageZone.classList.remove('dragover');
            console.log('Image drag leave');
        });
        
        imageZone.addEventListener('drop', function(e) {
            e.preventDefault();
            e.stopPropagation();
            imageZone.classList.remove('dragover');
            console.log('Image dropped, files:', e.dataTransfer.files);
            if (e.dataTransfer.files.length > 0) {
                processFile(e.dataTransfer.files[0], 'image');
            }
        });
    } else {
        console.error('Image upload elements NOT found!');
    }
    
    console.log('=== FILE UPLOAD SETUP COMPLETE ===');
}

function setupManualEntryListeners() {
    console.log('Setting up manual entry listeners');
    const manualInputs = document.querySelectorAll('#manualEntrySection input[type="number"]');
    console.log(`Found ${manualInputs.length} manual input fields`);
    
    manualInputs.forEach(input => {
        ['input', 'change'].forEach(eventType => {
            input.addEventListener(eventType, function() {
                console.log(`Manual input: ${input.name} = ${input.value}`);
                updateAnalyzeButton();
                updateStepIndicator();
            });
        });
    });
}

function updateAnalysisMode(mode) {
    console.log(`Switching to ${mode} mode`);
    const advancedSection = document.getElementById('advancedParamSection');
    
    if (mode === 'advanced') {
        if (advancedSection) {
            advancedSection.classList.remove('d-none');
            console.log('Advanced parameters shown');
        }
    } else {
        if (advancedSection) {
            advancedSection.classList.add('d-none');
            const advancedInputs = advancedSection.querySelectorAll('input[type="number"]');
            advancedInputs.forEach(input => input.value = '');
            console.log('Advanced parameters hidden and cleared');
        }
    }
    
    updateAnalyzeButton();
    updateStepIndicator();
}

async function processFile(file, type) {
    console.log(`\n=== PROCESSING ${type.toUpperCase()} FILE ===`);
    console.log('File name:', file.name);
    console.log('File type:', file.type);
    console.log('File size:', file.size, 'bytes');
    
    const zone = document.getElementById(`${type}UploadZone`);
    const info = document.getElementById(`${type}FileInfo`);
    
    if (!zone || !info) {
        console.error(`Missing elements for ${type} upload!`);
        return;
    }
    
    zone.classList.remove('uploaded', 'error');
    info.classList.add('d-none');
    
    // Validation
    const allowedPdfTypes = ['application/pdf'];
    const allowedImageTypes = ['image/jpeg', 'image/png', 'image/gif', 'image/tiff', 'image/bmp', 'image/jpg'];
    const maxSize = type === 'pdf' ? 20 * 1024 * 1024 : 30 * 1024 * 1024;

    if (file.size > maxSize) {
        console.error('File too large');
        showFileInfo(info, file.name, 'error');
        showAlert(`File is too large. Maximum: ${type === 'pdf' ? '20MB' : '30MB'}`, 'danger');
        return;
    }

    const allowedTypes = type === 'pdf' ? allowedPdfTypes : allowedImageTypes;
    if (!allowedTypes.includes(file.type)) {
        console.error('Invalid file type:', file.type);
        showFileInfo(info, file.name, 'error');
        showAlert(`Invalid file type. Expected: ${allowedTypes.join(', ')}`, 'danger');
        return;
    }
    
    console.log('File validation passed');
    
    // Store file
    if (type === 'pdf') {
        uploadedPdfFile = file;
        console.log('PDF file stored successfully');
    } else {
        uploadedImageFile = file;
        console.log('Image file stored successfully');
    }
    
    // Update UI
    showFileInfo(info, file.name, 'success');
    zone.classList.add('uploaded');
    
    // Show image preview
    if (type === 'image') {
        const preview = document.getElementById('imagePreview');
        if (preview) {
            const reader = new FileReader();
            reader.onload = function(e) {
                preview.classList.remove('d-none');
                const img = preview.querySelector('img');
                if (img) {
                    img.src = e.target.result;
                    console.log('Image preview updated');
                }
            };
            reader.readAsDataURL(file);
        }
    }
    
    updateAnalyzeButton();
    updateStepIndicator();
    console.log('=== FILE PROCESSING COMPLETE ===\n');
}

function showFileInfo(infoElement, filename, status = 'success') {
    if (!infoElement) return;
    
    infoElement.classList.remove('d-none', 'success', 'error');
    infoElement.classList.add(status);
    
    const filenameSpan = infoElement.querySelector('.filename');
    if (filenameSpan) {
        filenameSpan.textContent = filename;
    }
}

function clearPdfFile() {
    console.log('Clearing PDF file');
    const zone = document.getElementById('pdfUploadZone');
    const info = document.getElementById('pdfFileInfo');
    const input = document.getElementById('pdfFileInput');
    
    if (zone) zone.classList.remove('uploaded');
    if (info) info.classList.add('d-none');
    if (input) input.value = '';
    uploadedPdfFile = null;
    
    updateAnalyzeButton();
    updateStepIndicator();
}

function clearImageFile() {
    console.log('Clearing image file');
    const zone = document.getElementById('imageUploadZone');
    const info = document.getElementById('imageFileInfo');
    const input = document.getElementById('imageFileInput');
    const preview = document.getElementById('imagePreview');
    
    if (zone) zone.classList.remove('uploaded');
    if (info) info.classList.add('d-none');
    if (preview) preview.classList.add('d-none');
    if (input) input.value = '';
    uploadedImageFile = null;
    
    updateAnalyzeButton();
    updateStepIndicator();
}

function updateAnalyzeButton() {
    const analyzeBtn = document.getElementById('analyzeBtn');
    if (!analyzeBtn) return;
    
    const hasPdf = !!uploadedPdfFile;
    const hasImage = !!uploadedImageFile;
    const hasManualData = checkManualData();
    
    console.log('Button state:', { hasPdf, hasImage, hasManualData });
    
    if (hasPdf || hasImage || hasManualData) {
        analyzeBtn.disabled = false;
        analyzeBtn.style.background = 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)';
        analyzeBtn.style.cursor = 'pointer';
        console.log('Analyze button ENABLED');
    } else {
        analyzeBtn.disabled = true;
        analyzeBtn.style.background = 'linear-gradient(135deg, #adb5bd 0%, #6c757d 100%)';
        analyzeBtn.style.cursor = 'not-allowed';
        console.log('Analyze button DISABLED');
    }
}

function checkManualData() {
    const inputs = document.querySelectorAll('#manualEntrySection input[type="number"]');
    const hasData = Array.from(inputs).some(input => {
        const value = input.value.trim();
        return !input.disabled && value !== '' && !isNaN(parseFloat(value));
    });
    return hasData;
}

function updateStepIndicator() {
    const hasPdf = !!uploadedPdfFile;
    const hasImage = !!uploadedImageFile;
    const hasManualData = checkManualData();
    
    const step2 = document.getElementById('step2');
    const step3 = document.getElementById('step3');
    
    if (step2 && (hasPdf || hasImage || hasManualData)) {
        step2.classList.add('completed');
    } else if (step2) {
        step2.classList.remove('completed');
    }
    
    if (step3 && (hasPdf || hasImage || hasManualData)) {
        step3.classList.add('active');
    } else if (step3) {
        step3.classList.remove('active');
    }
}

async function startAnalysis() {
    console.log('\n=== STARTING ANALYSIS ===');
    
    const sessionId = document.getElementById('sessionId')?.value;
    const selectedModeElement = document.querySelector('.mode-card.active');
    const selectedMode = selectedModeElement ? selectedModeElement.dataset.mode : 'cbc';
    
    console.log('Session ID:', sessionId);
    console.log('Selected mode:', selectedMode);
    console.log('Uploaded PDF:', uploadedPdfFile);
    console.log('Uploaded Image:', uploadedImageFile);
    
    const analyzeBtn = document.getElementById('analyzeBtn');
    const progressSection = document.getElementById('analysisProgress');
    
    if (analyzeBtn) analyzeBtn.disabled = true;
    if (progressSection) progressSection.classList.remove('d-none');
    
    updateAnalysisStep('step-upload', 'active');
    updateProgressBar(10);
    
    try {
        if (uploadedPdfFile) {
            console.log('Uploading PDF...');
            const pdfResponse = await uploadFile(uploadedPdfFile, sessionId, '/api/upload_pdf');
            console.log('PDF upload response:', pdfResponse);
            
            if (pdfResponse.extracted_values) {
                populateManualEntries(pdfResponse.extracted_values);
            }
            updateAnalysisStep('step-upload', 'complete');
            updateAnalysisStep('step-blood', 'active');
            updateProgressBar(40);
        }
    
        if (uploadedImageFile) {
            console.log('Uploading image...');
            const imageResponse = await uploadFile(uploadedImageFile, sessionId, '/api/upload_image');
            console.log('Image upload response:', imageResponse);
            
            updateAnalysisStep('step-upload', 'complete');
            updateAnalysisStep('step-image', 'active');
            updateProgressBar(60);
        }
        
        console.log('Running analysis...');
        updateAnalysisStep('step-fusion', 'active');
        updateProgressBar(80);

        const analysisData = {
            session_id: sessionId,
            mode: selectedMode,
            manual_blood_values: checkManualData() ? collectBloodValues() : null
        };

        console.log('Analysis request data:', analysisData);

        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(analysisData)
        });

        const result = await response.json();
        console.log('Analysis result:', result);

        if (response.ok && result.success) {
            updateAnalysisStep('step-fusion', 'complete');
            updateAnalysisStep('step-complete', 'complete');
            updateProgressBar(100);

            setTimeout(() => {
                window.location.href = `/results/${sessionId}`;
            }, 500);
        } else {
            throw new Error(result.error || 'Analysis failed');
        }
        
    } catch (error) {
        console.error('Analysis error:', error);
        showAlert(`Analysis failed: ${error.message}`, 'danger');
        if (analyzeBtn) analyzeBtn.disabled = false;
        if (progressSection) progressSection.classList.add('d-none');
    }
}

async function uploadFile(file, sessionId, endpoint) {
    const formData = new FormData();
    formData.append(endpoint.includes('pdf') ? 'pdf_file' : 'image_file', file);
    formData.append('session_id', sessionId);
    
    console.log(`Uploading to ${endpoint}...`);
    
    const response = await fetch(endpoint, {
        method: 'POST',
        body: formData
    });
    
    if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.error || 'File upload failed');
    }
    
    return response.json();
}

function collectBloodValues() {
    const values = {};
    const inputs = document.querySelectorAll('#manualEntrySection input[type="number"]');
    
    inputs.forEach(input => {
        const value = input.value.trim();
        if (!input.disabled && value !== '' && !isNaN(parseFloat(value))) {
            values[input.name] = parseFloat(value);
        }
    });
    
    console.log('Collected blood values:', values);
    return values;
}

function populateManualEntries(extractedValues) {
    console.log('Populating manual entries:', extractedValues);
    for (const key in extractedValues) {
        const input = document.querySelector(`input[name="${key}"]`);
        if (input && extractedValues[key] !== null) {
            input.value = extractedValues[key];
        }
    }
    updateAnalyzeButton();
    updateStepIndicator();
}

function updateAnalysisStep(stepId, status) {
    const step = document.getElementById(stepId);
    if (!step) return;

    step.classList.remove('active', 'complete', 'error');
    
    switch (status) {
        case 'active':
            step.classList.add('active');
            break;
        case 'complete':
            step.classList.add('complete');
            break;
        case 'error':
            step.classList.add('error');
            break;
    }
}

function updateProgressBar(percentage) {
    const progressBar = document.getElementById('overallProgress');
    if (progressBar) {
        progressBar.style.width = percentage + '%';
        progressBar.setAttribute('aria-valuenow', percentage);
    }
}

function showAlert(message, type) {
    const alertHtml = `
        <div class="alert alert-${type} alert-dismissible fade show" role="alert" 
             style="position: fixed; top: 20px; right: 20px; z-index: 9999; max-width: 400px; box-shadow: 0 4px 12px rgba(0,0,0,0.15);">
            <i class="fas fa-exclamation-triangle me-2"></i>
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
    `;
    document.body.insertAdjacentHTML('beforeend', alertHtml);
    
    setTimeout(() => {
        const alerts = document.querySelectorAll('.alert');
        alerts.forEach(alert => alert.remove());
    }, 5000);
}

// Make functions globally accessible for HTML onclick attributes
window.clearPdfFile = clearPdfFile;
window.clearImageFile = clearImageFile;

// Initialize
document.addEventListener('DOMContentLoaded', initializeUpload);
console.log('Upload script loaded');