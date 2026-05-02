// Initialize Lucide Icons
lucide.createIcons();

// --- Live Clock ---
function updateClock() {
    const now = new Date();
    document.getElementById('system-clock').innerText = now.toLocaleTimeString('en-US', { hour12: false });
}
setInterval(updateClock, 1000);
updateClock();

// --- API Configuration ---
const API_BASE_URL = window.location.origin.includes("5500") || window.location.origin.includes("3000") 
    ? "http://localhost:8000" 
    : window.location.origin;

// --- State ---
let stats = {
    total: 1248,
    flagged: 42,
    blocked: 18
};

// Update Stats UI
function updateStatsUI() {
    document.getElementById('stat-total').innerText = stats.total.toLocaleString();
    document.getElementById('stat-flagged').innerText = stats.flagged.toLocaleString();
    document.getElementById('stat-blocked').innerText = stats.blocked.toLocaleString();
    
    const rate = ((stats.blocked + stats.flagged) / stats.total * 100).toFixed(1);
    document.getElementById('stat-rate').innerText = `${rate}%`;
}

// --- Predict Form Submit ---
document.getElementById('predict-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const btn = document.getElementById('btn-submit');
    btn.innerHTML = `<i data-lucide="loader" class="spin"></i> Processing...`;
    lucide.createIcons();
    
    // Build payload using defaults for unprovided fields
    const payload = {
        amount: parseFloat(document.getElementById('inp-amount').value),
        currency: 0,
        payment_method: 1,
        merchant_category: 2,
        country: 0,
        city: 0,
        latitude: 9.03,
        longitude: 38.74,
        account_age_days: 10,
        is_new_device: parseInt(document.getElementById('inp-device').value),
        failed_login_attempts: 0,
        previous_fraud_count: 0,
        daily_tx_count: 5,
        weekly_tx_count: 15,
        monthly_tx_count: 40,
        avg_tx_amount_7d: 200.0,
        avg_tx_amount_30d: 180.0,
        velocity_1hr: parseInt(document.getElementById('inp-velocity').value),
        time_since_last_tx: 300,
        hour_of_day: 12,
        day_of_week: 3,
        is_night_tx: parseInt(document.getElementById('inp-night').value),
        amount_deviation_ratio: 1.5,
        heuristic_risk_score: 2.0
    };

    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        
        if (!response.ok) throw new Error("API Error");
        
        const data = await response.json();
        showPredictionResult(data);
        addTransactionToStream(data, payload.amount);
        
    } catch (error) {
        console.error(error);
        alert("Failed to reach FraudShield AI. Is the FastAPI server running on port 8000?");
    } finally {
        btn.innerHTML = `<span>Score Transaction</span> <i data-lucide="arrow-right"></i>`;
        lucide.createIcons();
    }
});

// Show the result card
function showPredictionResult(data) {
    const card = document.getElementById('result-card');
    const badge = document.getElementById('res-badge');
    const prob = document.getElementById('res-prob');
    const reasonsList = document.getElementById('res-reasons');
    
    // Configure colors based on risk
    badge.className = `badge ${data.risk_level.toLowerCase()}`;
    badge.innerText = data.risk_level.toUpperCase();
    
    prob.innerText = `${(data.fraud_probability * 100).toFixed(1)}%`;
    prob.style.color = data.fraud_probability > 0.6 ? '#f87171' : data.fraud_probability > 0.3 ? '#facc15' : '#34d399';
    
    // Add reasons
    reasonsList.innerHTML = '';
    if (data.reason && data.reason.length > 0) {
        data.reason.forEach(r => {
            const li = document.createElement('li');
            li.innerText = r;
            reasonsList.appendChild(li);
        });
    } else {
        const li = document.createElement('li');
        li.innerText = "Transaction appears normal.";
        li.style.color = "#94a3b8";
        reasonsList.appendChild(li);
    }
    
    card.classList.remove('hidden');
    
    // Update stats
    stats.total++;
    if (data.risk_level === "Critical") stats.blocked++;
    else if (data.risk_level === "High" || data.risk_level === "Medium") stats.flagged++;
    updateStatsUI();
}

// Add row to live stream
function addTransactionToStream(data, amount) {
    const tbody = document.getElementById('stream-body');
    const tr = document.createElement('tr');
    tr.className = `fade-in-row ${data.risk_level === 'Critical' ? 'row-critical' : data.risk_level === 'Safe' ? 'row-safe' : ''}`;
    
    const now = new Date();
    const timeStr = now.toLocaleTimeString('en-US', { hour12: false });
    
    let action = "PASS";
    let actionClass = "pass";
    
    if (data.risk_level === "Critical") { action = "BLOCK"; actionClass = "block"; }
    else if (data.risk_level === "High") { action = "FLAG"; actionClass = "flag"; }

    let probColor = data.fraud_probability > 0.6 ? '#f87171' : data.fraud_probability > 0.3 ? '#facc15' : '#94a3b8';

    tr.innerHTML = `
        <td>${data.transaction_id.substring(0, 8).toUpperCase()}</td>
        <td>${timeStr}</td>
        <td>ETB ${amount.toFixed(2)}</td>
        <td style="color: ${probColor}; font-weight: 700;">${data.fraud_probability.toFixed(4)}</td>
        <td style="text-align: center;">${data.risk_level}</td>
        <td style="text-align: center;"><span class="action-label ${actionClass}">${action}</span></td>
    `;
    
    tbody.insertBefore(tr, tbody.firstChild);
    
    if (tbody.children.length > 15) {
        tbody.removeChild(tbody.lastChild);
    }
}

// --- Background Simulation ---
// Simulates background traffic hitting the API
setInterval(() => {
    const isFraud = Math.random() > 0.95;
    const amount = isFraud ? (Math.random() * 8000 + 2000) : (Math.random() * 500 + 10);
    
    const simData = {
        transaction_id: crypto.randomUUID(),
        fraud_probability: isFraud ? (Math.random() * 0.4 + 0.6) : (Math.random() * 0.15),
        risk_level: isFraud ? (Math.random() > 0.5 ? "Critical" : "High") : "Safe"
    };
    
    addTransactionToStream(simData, amount);
    
    stats.total++;
    if (simData.risk_level === "Critical") stats.blocked++;
    else if (simData.risk_level === "High") stats.flagged++;
    
    updateStatsUI();
}, 2500);
