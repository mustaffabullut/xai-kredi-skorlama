/**
 * XAI Credit Scoring App - Frontend Engine
 * Handles user interactions, API requests, and rendering charts & reports.
 */

// -- CONSTANTS & GLOBAL STATE --------------------------------------------------
const API_URL = '/api/v1/score_raw';
let activeCharts = {
    combined: null,
    shap: null,
    lime: null
};

// Ready templates for fast testing
const GOOD_PROFILE = {
    checking_account_status: "A13",
    duration_months: 12,
    credit_history: "A34",
    purpose: "A43",
    credit_amount: 150000,
    savings_account: "A63",
    employment_since: "A74",
    installment_rate: 2,
    personal_status_sex: "A93",
    other_debtors: "A101",
    residence_since: 3,
    property: "A121",
    age: 45,
    other_installment_plans: "A143",
    housing: "A152",
    existing_credits: 2,
    job: "A173",
    num_dependents: 1,
    telephone: "A192",
    foreign_worker: "A201"
};

const BAD_PROFILE = {
    checking_account_status: "A11",
    duration_months: 36,
    credit_history: "A30",
    purpose: "A49",
    credit_amount: 800000,
    savings_account: "A61",
    employment_since: "A71",
    installment_rate: 4,
    personal_status_sex: "A92",
    other_debtors: "A101",
    residence_since: 2,
    property: "A124",
    age: 22,
    other_installment_plans: "A141",
    housing: "A151",
    existing_credits: 1,
    job: "A172",
    num_dependents: 2,
    telephone: "A191",
    foreign_worker: "A201"
};

// -- INITIALIZATION ------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
    setupTabListeners();
    setupTemplateListeners();
    setupFormSubmission();
    checkBackendHealth();
});

// -- TAB NAVIGATION ------------------------------------------------------------
function setupTabListeners() {
    // Form tab buttons
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            const targetId = btn.getAttribute('data-tab');
            document.querySelectorAll('.tab-content').forEach(content => {
                content.classList.remove('active');
            });
            document.getElementById(targetId).classList.add('active');
        });
    });

    // XAI Chart tab buttons
    const xaiTabBtns = document.querySelectorAll('.xai-tab-btn');
    xaiTabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            xaiTabBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            const targetId = btn.getAttribute('data-xai-tab');
            document.querySelectorAll('.xai-tab-content').forEach(content => {
                content.classList.remove('active');
            });
            document.getElementById(targetId).classList.add('active');
        });
    });
}

// -- TEMPLATE LOADING ----------------------------------------------------------
function setupTemplateListeners() {
    document.getElementById('load-good-profile').addEventListener('click', () => {
        fillForm(GOOD_PROFILE);
        showStatusNotification('Düşük Riskli Müşteri Şablonu yüklendi!', 'info');
    });

    document.getElementById('load-bad-profile').addEventListener('click', () => {
        fillForm(BAD_PROFILE);
        showStatusNotification('Yüksek Riskli Müşteri Şablonu yüklendi!', 'warning');
    });
}

function fillForm(profile) {
    Object.keys(profile).forEach(key => {
        const input = document.getElementById(key);
        if (input) {
            input.value = profile[key];
        }
    });
}

// -- FORM SUBMISSION & API CALS ------------------------------------------------
function setupFormSubmission() {
    const form = document.getElementById('scoring-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = document.getElementById('btn-text');
    const btnSpinner = document.getElementById('btn-spinner');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Show loading state
        submitBtn.disabled = true;
        btnText.innerHTML = 'Hesaplanıyor...';
        btnSpinner.classList.remove('hide');

        // Gather data
        const formData = getFormData();
        
        try {
            const response = await fetch(API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.detail?.detail || 'Bilinmeyen bir sunucu hatası oluştu.');
            }

            const result = await response.json();
            renderResults(result, formData);
        } catch (error) {
            console.error('API Error:', error);
            alert(`HATA: Kredi risk analizi gerçekleştirilemedi.\n\nDetay: ${error.message}`);
        } finally {
            // Restore button state
            submitBtn.disabled = false;
            btnText.innerHTML = '<i class="fa-solid fa-calculator"></i> Analiz Et';
            btnSpinner.classList.add('hide');
        }
    });
}

function getFormData() {
    const fields = [
        'checking_account_status', 'duration_months', 'credit_history', 'purpose',
        'credit_amount', 'savings_account', 'employment_since', 'installment_rate',
        'personal_status_sex', 'other_debtors', 'residence_since', 'property', 'age',
        'other_installment_plans', 'housing', 'existing_credits', 'job',
        'num_dependents', 'telephone', 'foreign_worker'
    ];

    const data = {};
    fields.forEach(field => {
        const input = document.getElementById(field);
        if (input.type === 'number') {
            data[field] = parseFloat(input.value);
        } else {
            data[field] = input.value;
        }
    });
    return data;
}

// -- RENDER RESULTS -----------------------------------------------------------
function renderResults(result, rawInput) {
    // Hide welcome state, show results state
    document.getElementById('welcome-container').classList.add('hide');
    document.getElementById('results-container').classList.remove('hide');

    // Scroll to results container
    document.getElementById('results-container').scrollIntoView({ behavior: 'smooth' });

    // 1. Render Gauge Puanı
    const riskPercent = result.prediction.risk_score_percent;
    const riskLabel = result.prediction.label;
    const isHighRisk = result.prediction.label_binary === 1;

    document.getElementById('risk-percent').innerText = `${riskPercent}%`;
    document.getElementById('risk-text').innerText = riskLabel;
    
    // Set gauge styling & gauge color
    const gaugeText = document.getElementById('risk-text');
    const progressCircle = document.getElementById('progress-circle');
    
    const r = progressCircle.r.baseVal.value;
    const circumference = 2 * Math.PI * r;
    const strokeDashoffset = circumference - (riskPercent / 100) * circumference;
    progressCircle.style.strokeDashoffset = strokeDashoffset;

    if (isHighRisk) {
        progressCircle.style.stroke = '#ef4444'; // Red
        gaugeText.style.color = '#ef4444';
        gaugeText.style.background = 'rgba(239, 68, 68, 0.15)';
    } else {
        progressCircle.style.stroke = '#10b981'; // Green
        gaugeText.style.color = '#10b981';
        gaugeText.style.background = 'rgba(16, 185, 129, 0.15)';
    }

    // Set class probabilities
    const probGood = (result.prediction.probability.dusuk_risk * 100).toFixed(1);
    const probBad = (result.prediction.probability.yuksek_risk * 100).toFixed(1);
    document.getElementById('prob-good-val').innerText = `${probGood}%`;
    document.getElementById('prob-bad-val').innerText = `${probBad}%`;

    // 2. Render Fast Stats
    document.getElementById('processing-time').innerText = `${result.processing_time_ms} ms`;
    document.getElementById('stat-amount').innerText = `${rawInput.credit_amount.toLocaleString('tr-TR')} TL`;
    document.getElementById('stat-duration').innerText = `${rawInput.duration_months} Ay`;

    // Model badge removed for minimalist UI

    // 3. Render XAI Charts
    renderXaiCharts(result.xai_analysis);

    // 4. Render LLM Markdown Report
    renderLLMReport(result.llm_report);
}

// -- RENDER XAI CHARTS ---------------------------------------------------------
function renderXaiCharts(xaiData) {
    // Destroy previous charts if they exist
    Object.keys(activeCharts).forEach(key => {
        if (activeCharts[key]) {
            activeCharts[key].destroy();
        }
    });

    const options = {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                display: false
            },
            tooltip: {
                padding: 10,
                cornerRadius: 8,
                titleFont: { size: 13, weight: 'bold' },
                bodyFont: { size: 12 }
            }
        },
        scales: {
            x: {
                grid: { color: 'rgba(255, 255, 255, 0.05)' },
                ticks: { color: '#9ca3af' }
            },
            y: {
                grid: { display: false },
                ticks: { color: '#f3f4f6', font: { weight: 'bold' } }
            }
        }
    };

    // A. Birleşik Önem Grafiği (Combined Tab)
    const combinedFeatures = xaiData.combined_top_features;
    const combinedLabels = combinedFeatures.map(f => f.feature_tr);
    const combinedData = combinedFeatures.map(f => f.combined_importance);
    const combinedColors = combinedFeatures.map(f => f.direction === 'risk_artiran' ? 'rgba(239, 68, 68, 0.75)' : 'rgba(16, 185, 129, 0.75)');
    const combinedBorders = combinedFeatures.map(f => f.direction === 'risk_artiran' ? '#ef4444' : '#10b981');

    activeCharts.combined = new Chart(document.getElementById('combined-chart'), {
        type: 'bar',
        data: {
            labels: combinedLabels,
            datasets: [{
                data: combinedData,
                backgroundColor: combinedColors,
                borderColor: combinedBorders,
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            ...options,
            plugins: {
                ...options.plugins,
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const index = context.dataIndex;
                            const feat = combinedFeatures[index];
                            const dirStr = feat.direction === 'risk_artiran' ? 'Riski Artıran' : 'Riski Azaltan';
                            return ` Önem Skoru: ${feat.combined_importance} (${dirStr})`;
                        }
                    }
                }
            }
        }
    });

    // B. SHAP Global Katkı Grafiği
    const shapFeatures = xaiData.shap_top_features;
    const shapLabels = shapFeatures.map(f => f.feature_tr);
    const shapData = shapFeatures.map(f => f.shap_value);
    const shapColors = shapFeatures.map(f => f.shap_value > 0 ? 'rgba(239, 68, 68, 0.75)' : 'rgba(16, 185, 129, 0.75)');
    const shapBorders = shapFeatures.map(f => f.shap_value > 0 ? '#ef4444' : '#10b981');

    activeCharts.shap = new Chart(document.getElementById('shap-chart'), {
        type: 'bar',
        data: {
            labels: shapLabels,
            datasets: [{
                data: shapData,
                backgroundColor: shapColors,
                borderColor: shapBorders,
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            ...options,
            plugins: {
                ...options.plugins,
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const val = context.parsed.x;
                            return ` SHAP Değeri: ${val > 0 ? '+' : ''}${val.toFixed(4)}`;
                        }
                    }
                }
            }
        }
    });

    // C. LIME Lokal Koşul Ağırlığı Grafiği
    const limeFeatures = xaiData.lime_top_features;
    const limeLabels = limeFeatures.map(f => f.condition);
    const limeData = limeFeatures.map(f => f.lime_weight);
    const limeColors = limeFeatures.map(f => f.lime_weight > 0 ? 'rgba(239, 68, 68, 0.75)' : 'rgba(16, 185, 129, 0.75)');
    const limeBorders = limeFeatures.map(f => f.lime_weight > 0 ? '#ef4444' : '#10b981');

    activeCharts.lime = new Chart(document.getElementById('lime-chart'), {
        type: 'bar',
        data: {
            labels: limeLabels,
            datasets: [{
                data: limeData,
                backgroundColor: limeColors,
                borderColor: limeBorders,
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            ...options,
            plugins: {
                ...options.plugins,
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const val = context.parsed.x;
                            return ` LIME Ağırlığı: ${val > 0 ? '+' : ''}${val.toFixed(4)}`;
                        }
                    }
                }
            }
        }
    });
}

// -- RENDER LLM REPORT ---------------------------------------------------------
function renderLLMReport(llmReport) {
    const reportContainer = document.getElementById('llm-report-content');
    
    // Set LLM metadata
    const llmBadge = document.getElementById('llm-model-badge');
    if (llmBadge) {
        llmBadge.innerHTML = `<i class="fa-solid fa-brain"></i> Model: ${llmReport.model_used}`;
    }
    
    // Parse markdown response using Marked.js
    if (window.marked && llmReport.report_text) {
        // Set options for Marked
        marked.setOptions({
            breaks: true,
            gfm: true
        });
        reportContainer.innerHTML = marked.parse(llmReport.report_text);
    } else {
        // Fallback simple HTML parser if marked library is not available
        reportContainer.innerHTML = `<pre style="white-space: pre-wrap; font-family: var(--font-body);">${llmReport.report_text}</pre>`;
    }
}

// -- UTILITIES & SYSTEM CHECK --------------------------------------------------
async function checkBackendHealth() {
    try {
        const response = await fetch('/api/v1/health');
        if (response.ok) {
            const health = await response.json();
            const statusInd = document.querySelector('.status-indicator');
            const statusText = document.getElementById('system-status');
            
            if (health.status === 'healthy') {
                statusInd.className = 'status-indicator online';
                statusText.innerHTML = `<span class="status-indicator online"></span> Sistem Aktif - Model Yüklendi (${health.model_name})`;
            } else {
                statusInd.className = 'status-indicator degraded';
                statusText.innerHTML = `<span class="status-indicator degraded"></span> API Degraded`;
            }
        }
    } catch (error) {
        console.warn('Backend is down or health check failed', error);
        const statusInd = document.querySelector('.status-indicator');
        const statusText = document.getElementById('system-status');
        statusInd.className = 'status-indicator offline';
        statusText.innerHTML = `<span class="status-indicator offline"></span> Bağlantı Yok`;
    }
}

function showStatusNotification(msg, type = 'info') {
    // Basic browser console log, or we could add a temporary toast alert
    console.log(`[Notification] [${type.toUpperCase()}] ${msg}`);
}
