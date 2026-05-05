/* Cancer Detection System - Results Page JavaScript - CORRECTED VERSION */

// --- Helper Functions ---

function getRiskColor(riskLevel) {
    switch (riskLevel?.toLowerCase()) {
        case 'high':
        case 'very high':
            return '#dc3545'; // Red
        case 'moderate':
        case 'low-moderate':
            return '#ffc107'; // Yellow
        case 'low':
            return '#28a745'; // Green
        default:
            return '#6c757d'; // Gray
    }
}

function getRiskDescription(riskLevel) {
    switch (riskLevel?.toLowerCase()) {
        case 'high':
        case 'very high':
            return 'The combined analysis suggests a high probability of malignancy. Urgent clinical follow-up is recommended.';
        case 'moderate':
        case 'low-moderate':
            return 'The analysis indicates a moderate probability. Further clinical investigation and monitoring are advised.';
        case 'low':
            return 'The analysis suggests a low probability. Continue routine health monitoring as per standard guidelines.';
        default:
            return 'Risk level could not be determined due to incomplete data or inconclusive results.';
    }
}

function getRecommendationClass(riskLevel) {
    switch (riskLevel?.toLowerCase()) {
        case 'high':
        case 'very high':
            return 'urgent';
        case 'moderate':
        case 'low-moderate':
            return 'high-priority';
        case 'low':
            return 'routine';
        default:
            return 'standard';
    }
}

/**
 * FIXED: Extract cancer probability correctly from image analysis results
 */
function extractCancerProbability(analysisResult) {
    if (!analysisResult || analysisResult.error) {
        console.log('Image analysis error or missing');
        return 0;
    }

    const pred = analysisResult.prediction_results;
    if (!pred) {
        console.log('No prediction_results in image analysis');
        return 0;
    }

    console.log('Image prediction_results:', pred);

    // PRIORITY 1: Use the pre-calculated cancer_probability from 2-class mapping
    if (pred.cancer_probability !== undefined && pred.cancer_probability !== null) {
        console.log('Using cancer_probability:', pred.cancer_probability);
        return pred.cancer_probability;
    }

    // PRIORITY 2: Use 2-class probabilities if available
    if (pred.class_probabilities_2class) {
        const cancerProb = pred.class_probabilities_2class['Cancer'];
        if (cancerProb !== undefined) {
            console.log('Using 2-class Cancer probability:', cancerProb);
            return cancerProb;
        }
    }

    // PRIORITY 3: Calculate from 3-class probabilities (Benign + Malignant)
    if (pred.class_probabilities) {
        const probs = pred.class_probabilities;
        let cancerProb = 0;

        // Try named classes first
        if (probs['Benign'] !== undefined && probs['Malignant'] !== undefined) {
            cancerProb = probs['Benign'] + probs['Malignant'];
            console.log('Calculated from 3-class:', cancerProb, '(Benign:', probs['Benign'], '+ Malignant:', probs['Malignant'], ')');
            return cancerProb;
        }

        // Try numeric indices (0=Normal, 1=Benign, 2=Malignant)
        if (probs[1] !== undefined && probs[2] !== undefined) {
            cancerProb = probs[1] + probs[2];
            console.log('Calculated from numeric indices:', cancerProb);
            return cancerProb;
        }
    }

    // PRIORITY 4: Use predicted class and confidence
    if (pred.predicted_class) {
        const predictedClass = pred.predicted_class;
        const confidence = pred.confidence_3class || pred.confidence_2class || 0.5;

        if (predictedClass === 'Malignant' || predictedClass === 'Benign') {
            console.log('Using predicted class confidence:', predictedClass, confidence);
            return confidence;
        }

        if (predictedClass === 'Normal') {
            console.log('Normal predicted, returning low probability');
            return 1 - confidence;
        }
    }

    console.log('Could not extract cancer probability, defaulting to 0');
    return 0;
}

/**
 * FIXED: Extract cancer probability for blood analysis
 */
function extractBloodCancerProbability(analysisResult) {
    if (!analysisResult || analysisResult.error) {
        console.log('Blood analysis error or missing');
        return 0;
    }

    const pred = analysisResult.prediction_results;
    if (!pred) {
        console.log('No prediction_results in blood analysis');
        return 0;
    }

    console.log('Blood prediction_results:', pred);

    // Direct cancer probability
    if (pred.cancer_probability !== undefined && pred.cancer_probability !== null) {
        console.log('Using blood cancer_probability:', pred.cancer_probability);
        return pred.cancer_probability;
    }

    // From class probabilities
    if (pred.class_probabilities) {
        const cancerProb = pred.class_probabilities['Cancer'] || pred.class_probabilities[1];
        if (cancerProb !== undefined) {
            console.log('Using blood class probability:', cancerProb);
            return cancerProb;
        }
    }

    // From predicted class
    if (pred.predicted_class === 'Cancer') {
        const confidence = pred.confidence || 0.5;
        console.log('Blood predicted Cancer with confidence:', confidence);
        return confidence;
    }

    console.log('Blood: No Cancer detected');
    return 0;
}

/**
 * FIXED: Determine overall risk level based on probabilities
 */
function determineRiskLevel(cancerProbability) {
    if (cancerProbability >= 0.7) {
        return 'High';
    } else if (cancerProbability >= 0.5) {
        return 'Moderate';
    } else if (cancerProbability >= 0.3) {
        return 'Low-Moderate';
    } else {
        return 'Low';
    }
}

document.addEventListener('DOMContentLoaded', function() {
    const pathSegments = window.location.pathname.split('/');
    const sessionId = pathSegments[pathSegments.length - 1];

    if (sessionId) {
        const sessionIdEl = document.getElementById('sessionIdDisplay');
        if (sessionIdEl) sessionIdEl.textContent = sessionId;

        const storedResult = localStorage.getItem("analysis_result_" + sessionId);

        if (storedResult) {
            console.log("Found results in localStorage. Rendering locally.");
            const results = JSON.parse(storedResult);
            renderAllSections({
                success: true,
                results: results
            });
        } else {
            console.log("No results found in localStorage. Fetching from server.");
            fetchAndRenderResults(sessionId);
        }
    } else {
        if (typeof showAlert === 'function') {
            showAlert('Could not find session ID for results.', 'danger');
        }
    }
});

async function fetchAndRenderResults(sessionId) {
    if (typeof showLoading === 'function') {
        showLoading('Fetching final analysis report...');
    }

    try {
        const response = await fetch(`/api/results/${sessionId}`);

        if (!response.ok) {
            const contentType = response.headers.get("content-type");
            const errorData = (contentType && contentType.indexOf("application/json") !== -1) ?
                await response.json() :
                {
                    error: `Server error with status ${response.status}`
                };

            throw new Error(errorData.error || `Server returned status ${response.status}`);
        }

        const data = await response.json();
        renderAllSections(data);

    } catch (error) {
        console.error('Error fetching results:', error);
        if (typeof showAlert === 'function') {
            showAlert(`Error loading analysis: ${error.message}. Please try again.`, 'danger');
        }

        document.getElementById('riskLevel').textContent = 'Analysis Failed';
        document.getElementById('riskDescription').textContent = 'Check console for details.';

    } finally {
        if (typeof hideLoading === 'function') {
            hideLoading();
        }
    }
}

function renderAllSections(data) {
    console.log('=== RENDERING ALL SECTIONS ===');
    console.log('Full data received:', data);

    if (data.success && data.results) {
        const results = {
            blood_analysis: data.results?.blood_analysis || {},
            image_analysis: data.results?.image_analysis || {},
            fusion_analysis: data.results?.fusion_analysis || {},
            recommendations: data.results?.recommendations || {},
            gradcam_visualization: data.results?.gradcam_visualization,
            timestamp: data.results?.timestamp || new Date().toISOString(),
            analysis_mode: data.results?.analysis_mode || 'fusion'
        };

        console.log('Structured results:', results);

        renderOverallRisk(results);
        renderBloodAnalysis(results);
        renderImageAnalysis(results);
        renderFusionResults(results);
        renderRecommendations(results);
        renderMetadata(results);

        document.querySelectorAll('.loading-skeleton').forEach(el => el.style.display = 'none');

        if (typeof showAlert === 'function') {
            showAlert('Analysis report loaded successfully!', 'success');
        }
    } else {
        throw new Error('Invalid results structure received or analysis failed.');
    }
}

function renderMetadata(results) {
    if (typeof formatDate !== 'function') return;

    document.getElementById('analysisDate').textContent = formatDate(results.timestamp);
    document.getElementById('analysisMode').textContent = results.analysis_mode.toUpperCase();
    document.getElementById('processingTime').textContent = new Date().toLocaleTimeString();
}

function renderOverallRisk(results) {
    console.log('=== RENDERING OVERALL RISK ===');

    if (typeof formatPercentage !== 'function' || typeof formatDecimal !== 'function') return;

    const fusion = results.fusion_analysis || {};
    
    // FIXED: Extract probabilities correctly
    let finalProbability = 0;
    let riskLevel = 'Unknown';

    console.log('Fusion analysis:', fusion);
    console.log('Image analysis:', results.image_analysis);
    console.log('Blood analysis:', results.blood_analysis);

    // Priority 1: Use fusion analysis if available
    if (fusion.final_probability !== undefined && !fusion.error) {
        finalProbability = fusion.final_probability;
        console.log('Using fusion final_probability:', finalProbability);
    } 
    // Priority 2: Use cancer_probability from fusion
    else if (fusion.cancer_probability !== undefined && !fusion.error) {
        finalProbability = fusion.cancer_probability;
        console.log('Using fusion cancer_probability:', finalProbability);
    }
    // Priority 3: Use image analysis
    else if (results.image_analysis && !results.image_analysis.error) {
        finalProbability = extractCancerProbability(results.image_analysis);
        console.log('Using image analysis probability:', finalProbability);
    } 
    // Priority 4: Use blood analysis
    else if (results.blood_analysis && !results.blood_analysis.error) {
        finalProbability = extractBloodCancerProbability(results.blood_analysis);
        console.log('Using blood analysis probability:', finalProbability);
    }

    // Determine risk level from probability if not provided
    if (results.recommendations?.risk_level) {
        riskLevel = results.recommendations.risk_level;
        console.log('Using recommendations risk_level:', riskLevel);
    } else if (results.image_analysis?.prediction_results?.malignancy_risk?.risk_level) {
        riskLevel = results.image_analysis.prediction_results.malignancy_risk.risk_level;
        console.log('Using image malignancy risk_level:', riskLevel);
    } else {
        riskLevel = determineRiskLevel(finalProbability);
        console.log('Calculated risk_level from probability:', riskLevel);
    }

    console.log('FINAL VALUES - Probability:', finalProbability, 'Risk:', riskLevel);

    const confidence = fusion.confidence_score || results.recommendations?.confidence || finalProbability;

    // Update Overall Risk Circle
    const riskLevelEl = document.getElementById('riskLevel');
    const riskDescEl = document.getElementById('riskDescription');
    const riskPercentEl = document.getElementById('riskPercentage');
    const riskCircle = document.getElementById('riskCircle');
    const probIndicator = document.getElementById('probabilityIndicator');

    riskLevelEl.textContent = riskLevel;
    riskPercentEl.textContent = formatPercentage(finalProbability);
    riskDescEl.textContent = getRiskDescription(riskLevel);

    const riskColor = getRiskColor(riskLevel);
    const percentage = Math.round(finalProbability * 100);
    riskCircle.style.background = `conic-gradient(from 0deg, ${riskColor} ${percentage}%, #e0e0e0 ${percentage}% 100%)`;

    const indicatorPosition = Math.max(0, Math.min(100, percentage));
    probIndicator.style.left = `${indicatorPosition}%`;
    probIndicator.textContent = formatPercentage(finalProbability);

    document.getElementById('confidenceScore').textContent = formatDecimal(confidence * 100);

    let modalityCount = 0;
    if (results.blood_analysis && !results.blood_analysis.error) modalityCount++;
    if (results.image_analysis && !results.image_analysis.error) modalityCount++;
    document.getElementById('modalityCount').textContent = modalityCount;

    // Analysis Summary
    const summaryList = document.getElementById('analysisSummary');
    summaryList.innerHTML = '';

    const notes = [];
    
    // Add key findings
    if (results.image_analysis?.prediction_results) {
        const imgPred = results.image_analysis.prediction_results;
        notes.push(`Tissue analysis: ${imgPred.predicted_class} detected (${formatPercentage(imgPred.confidence_3class || 0)} confidence)`);
    }

    if (results.blood_analysis?.prediction_results) {
        const bloodPred = results.blood_analysis.prediction_results;
        notes.push(`Blood analysis: ${bloodPred.predicted_class} (${formatPercentage(bloodPred.confidence || 0)} confidence)`);
    }

    if (fusion.explanation?.fusion_summary) {
        notes.push(fusion.explanation.fusion_summary);
    }

    if (results.image_analysis?.medical_interpretation?.clinical_observations) {
        notes.push(...results.image_analysis.medical_interpretation.clinical_observations.slice(0, 1));
    }

    notes.slice(0, 4).forEach(note => {
        const li = document.createElement('li');
        li.textContent = note.replace(/\.$/, '');
        summaryList.appendChild(li);
    });
}

function renderBloodAnalysis(results) {
    if (typeof formatPercentage !== 'function') return;

    const bloodSection = document.getElementById('bloodResultsSection');
    const analysis = results.blood_analysis;

    if (!analysis || analysis.error) {
        bloodSection.style.display = 'none';
        return;
    }

    bloodSection.style.display = 'block';

    const bloodFindingsList = document.getElementById('bloodFindings');
    bloodFindingsList.innerHTML = '';

    const prediction = analysis.prediction_results?.predicted_class || 'N/A';
    const prob = extractBloodCancerProbability(analysis);

    const findings = analysis.medical_interpretation?.clinical_notes || [];

    if (findings.length === 0) {
        findings.push(`Prediction: ${prediction} (${formatPercentage(prob)} cancer probability)`);
        findings.push(`Confidence: ${formatPercentage(analysis.medical_interpretation?.confidence_level || 0)}`);
        findings.push(`Quality: ${analysis.medical_interpretation?.overall_quality || 'N/A'}`);
    }

    findings.slice(0, 3).forEach(finding => {
        const li = document.createElement('li');
        li.innerHTML = `<i class="fas fa-chart-line text-info me-2"></i>${finding}`;
        bloodFindingsList.appendChild(li);
    });

    const abnormalContainer = document.getElementById('abnormalValues');
    abnormalContainer.innerHTML = '';
    const abnormal = analysis.medical_interpretation?.abnormal_values || [];

    if (abnormal.length > 0) {
        abnormal.forEach(item => {
            const div = document.createElement('div');
            const styleClass = item.status?.toLowerCase() === 'high' || item.status?.toLowerCase() === 'low' ? 'alert-warning' : 'alert-info';
            div.className = `alert ${styleClass} p-2 mb-1`;
            div.innerHTML = `
                <i class="fas fa-exclamation-circle me-1"></i>
                ${item.parameter.toUpperCase().replace(/_/g, ' ')}: ${item.value} (${item.status})
            `;
            abnormalContainer.appendChild(div);
        });
    } else {
        abnormalContainer.innerHTML = '<p class="text-muted small">No significant abnormal values found.</p>';
    }

    const chartCanvas = document.getElementById('bloodFeatureChart');
    if (analysis.feature_importance?.top_features) {
        renderFeatureChart(chartCanvas, analysis.feature_importance.top_features);
    } else {
        const chartParent = chartCanvas.closest('.mb-3');
        if (chartParent) chartParent.style.display = 'none';
    }
}

function renderImageAnalysis(results) {
    if (typeof formatPercentage !== 'function' || typeof formatDecimal !== 'function') return;

    const imageSection = document.getElementById('imageResultsSection');
    const analysis = results.image_analysis;

    if (!analysis || analysis.error) {
        imageSection.style.display = 'none';
        return;
    }

    imageSection.style.display = 'block';

    // FIXED: Display correct tissue classification and probability
    const classificationEl = document.getElementById('tissueClassification');
    const pred = analysis.prediction_results || {};
    const predictedClass = pred.predicted_class || 'N/A';
    const confidence = formatPercentage(pred.confidence_3class || 0);
    const cancerProb = extractCancerProbability(analysis);
    const riskLevel = pred.malignancy_risk?.risk_level || 'Unknown';

    console.log('Image rendering - Class:', predictedClass, 'Confidence:', confidence, 'Cancer Prob:', cancerProb);

    classificationEl.innerHTML = `
        <div class="h5 fw-bold text-${predictedClass === 'Malignant' ? 'danger' : predictedClass === 'Benign' ? 'warning' : 'success'}">${predictedClass}</div>
        <small class="text-muted">Confidence: ${confidence}</small>
        <div class="mt-2">
            <small class="text-muted">Cancer Risk: ${formatPercentage(cancerProb)}</small><br>
            <small class="text-muted">Risk Level: ${riskLevel}</small>
        </div>
    `;

    const gradcamContainer = document.getElementById('gradcamContainer');
    gradcamContainer.innerHTML = '';

    if (results.gradcam_visualization) {
        const img = document.createElement('img');
        // Ensure the path starts with /static/
        const imgPath = results.gradcam_visualization.startsWith('/static/') 
            ? results.gradcam_visualization 
            : '/static/' + results.gradcam_visualization;
        img.src = imgPath;
        img.alt = 'Grad-CAM Visualization';
        img.className = 'img-fluid rounded shadow';
        img.onerror = function() {
            console.error('Failed to load Grad-CAM image from:', imgPath);
            gradcamContainer.innerHTML = '<p class="text-warning small">Grad-CAM visualization failed to load.</p>';
        };
        gradcamContainer.appendChild(img);

        const noteDiv = document.createElement('div');
        noteDiv.className = 'alert alert-info mt-3 small';
        noteDiv.innerHTML = `<i class="fas fa-bullseye me-2"></i>
                             The Grad-CAM heatmap highlights the regions of the image that were most influential in the model's prediction.`;
        gradcamContainer.appendChild(noteDiv);
    } else {
        gradcamContainer.innerHTML = '<p class="text-muted small">Grad-CAM visualization not available.</p>';
    }

    const qualityEl = document.getElementById('tissueQuality');
    const qualityScore = formatDecimal((analysis.tissue_analysis?.image_quality_score || 0) * 100);
    const stainingQuality = analysis.tissue_analysis?.staining_quality?.quality || 'N/A';

    qualityEl.innerHTML = `
        <p class="mb-1 small"><strong>Quality Score:</strong> ${qualityScore}%</p>
        <p class="mb-1 small"><strong>Staining:</strong> ${stainingQuality}</p>
        <p class="mb-0 small"><strong>Density:</strong> ${analysis.tissue_analysis?.cellular_density?.density || 'N/A'}</p>
    `;
}

function renderFusionResults(results) {
    if (typeof formatPercentage !== 'function') return;

    const fusionSection = document.getElementById('fusionResults');
    const fusion = results.fusion_analysis;

    if (!fusion || fusion.error) {
        fusionSection.style.display = 'none';
        return;
    }

    fusionSection.style.display = 'block';

    const fusionProb = fusion.final_probability || fusion.cancer_probability || 0;
    document.getElementById('fusionProbability').textContent = formatPercentage(fusionProb);
    document.getElementById('fusionMethod').textContent = `Method: ${fusion.fusion_method || 'Weighted Average'}`;

    // FIXED: Extract probabilities correctly for display
    const bloodProb = extractBloodCancerProbability(results.blood_analysis);
    const imageProb = extractCancerProbability(results.image_analysis);

    document.getElementById('bloodPrediction').textContent = results.blood_analysis?.prediction_results?.predicted_class || 'N/A';
    document.getElementById('bloodProbability').textContent = formatPercentage(bloodProb);

    document.getElementById('imagePrediction').textContent = results.image_analysis?.prediction_results?.predicted_class || 'N/A';
    document.getElementById('imageProbability').textContent = formatPercentage(imageProb);
}

function renderRecommendations(results) {
    const recs = results.recommendations;
    
    const riskLevel = recs.risk_level || 'Unknown';
    const primaryRecEl = document.getElementById('primaryRecommendation');

    primaryRecEl.className = `recommendation-card ${getRecommendationClass(riskLevel)}`;
    primaryRecEl.innerHTML = `
        <h6 class="fw-bold mb-2">
            <i class="fas fa-star me-1"></i>
            Primary Recommendation
        </h6>
        <p class="mb-0 small">${recs.primary_recommendation || 'Consult with healthcare provider'}</p>
    `;

    document.querySelector('.timeline-item').innerHTML = `
        <p class="mb-0 small fw-bold">${recs.follow_up_timeline || 'As advised by physician'}</p>
    `;

    const actionsList = document.getElementById('additionalActions');
    actionsList.innerHTML = '';
    const actions = recs.additional_recommendations || [];
    actions.forEach(action => {
        const li = document.createElement('li');
        li.className = 'small mb-1';
        li.innerHTML = `<i class="fas fa-caret-right me-1 text-primary"></i> ${action}`;
        actionsList.appendChild(li);
    });

    const referralEl = document.getElementById('specialistReferral');
    if (recs.specialist_referral) {
        referralEl.style.display = 'block';
    } else {
        referralEl.style.display = 'none';
    }
}

function renderFeatureChart(canvas, features) {
    if (typeof Chart === 'undefined') {
        console.error("Chart.js library is not loaded. Cannot render feature importance chart.");
        const chartParent = canvas.closest('.mb-3');
        if (chartParent) chartParent.style.display = 'none';
        return;
    }

    if (Chart.getChart(canvas)) {
        Chart.getChart(canvas).destroy();
    }

    const topFeatures = features.slice(0, 5);

    const labels = topFeatures.map(f => f.feature.toUpperCase().replace(/_/g, ' '));
    const data = topFeatures.map(f => f.contribution);
    const colors = topFeatures.map(f => f.contribution > 0 ? '#dc3545' : '#28a745');

    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Contribution to Cancer Risk',
                data: data,
                backgroundColor: colors,
                borderColor: colors,
                borderWidth: 1
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    beginAtZero: false,
                    title: {
                        display: true,
                        text: 'Risk Contribution (SHAP Value)'
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        title: function(context) {
                            return context[0].label;
                        },
                        label: function(context) {
                            let label = context.dataset.label || '';
                            if (label) {
                                label += ': ';
                            }
                            const value = context.parsed.x;
                            if (typeof formatDecimal !== 'function') {
                                return label + value;
                            }
                            label += `${value > 0 ? 'Increase' : 'Decrease'} Risk by ${formatDecimal(Math.abs(value))}`;
                            return label;
                        }
                    }
                }
            }
        }
    });
}