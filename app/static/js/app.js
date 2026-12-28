// ================= GLOBAL STATE =================
let biomarkerChart = null;
let historyTrendChart = null;
let latestBiomarkers = null;
let latestPrediction = null;
let lastDisplayedRiskPct = 0;
let riskCounterRaf = null;
let isInitialPresetLoad = true;

const authState = {
    authenticated: false,
    user: null,
    expiresAt: null,
    sessionType: null
};

// ================= TAB MANAGEMENT =================
const tabBtnPredict = document.getElementById('tabBtnPredict');
const tabBtnDashboard = document.getElementById('tabBtnDashboard');
const tabBtnChat = document.getElementById('tabBtnChat');
const tabBtnModel = document.getElementById('tabBtnModel');

const predictorSection = document.getElementById('predictorSection');
const dashboardSection = document.getElementById('dashboardSection');
const chatSection = document.getElementById('chatSection');
const modelSection = document.getElementById('modelSection');

const ACTIVE_TAB_CLASS = 'text-[11px] sm:text-sm font-semibold px-2.5 sm:px-3.5 py-2 rounded-xl bg-gradient-to-r from-brand-600 to-orchid-600 text-white shadow-md shadow-brand-500/25 transition-all whitespace-nowrap';
const INACTIVE_TAB_CLASS = 'text-[11px] sm:text-sm font-semibold px-2.5 sm:px-3.5 py-2 rounded-xl bg-slate-800/80 text-slate-300 hover:bg-slate-700/80 hover:text-white transition-all whitespace-nowrap';

function replayPanelAnimation(el) {
    if (!el) return;
    el.classList.remove('tab-panel-enter');
    void el.offsetWidth; // trigger reflow so animation replays cleanly
    el.classList.add('tab-panel-enter');
}

function switchTab(tabName) {
    const sections = {
        predict: predictorSection,
        dashboard: dashboardSection,
        chat: chatSection,
        model: modelSection
    };

    Object.entries(sections).forEach(([key, sec]) => {
        if (!sec) return;
        const show = key === tabName;
        sec.classList.toggle('hidden', !show);
        if (show) replayPanelAnimation(sec);
    });

    if (tabBtnPredict) tabBtnPredict.className = tabName === 'predict' ? ACTIVE_TAB_CLASS : INACTIVE_TAB_CLASS;
    if (tabBtnDashboard) tabBtnDashboard.className = tabName === 'dashboard' ? ACTIVE_TAB_CLASS : INACTIVE_TAB_CLASS;
    if (tabBtnChat) tabBtnChat.className = `${tabName === 'chat' ? ACTIVE_TAB_CLASS : INACTIVE_TAB_CLASS} flex items-center`;
    if (tabBtnModel) tabBtnModel.className = tabName === 'model' ? ACTIVE_TAB_CLASS : INACTIVE_TAB_CLASS;

    const floatingBtn = document.getElementById('floatingChatBtn');
    if (floatingBtn) floatingBtn.classList.toggle('hidden', tabName === 'chat');

    if (tabName === 'chat') {
        toggleChatDrawer(false);
        fetchChatStatus();
        updateContextSnapshot();
        scrollChatToBottom();
    } else if (tabName === 'model') {
        fetchModelMetrics();
    } else if (tabName === 'dashboard') {
        renderUserDashboard();
    }
}

if (tabBtnPredict) tabBtnPredict.addEventListener('click', () => switchTab('predict'));
if (tabBtnDashboard) tabBtnDashboard.addEventListener('click', () => switchTab('dashboard'));
if (tabBtnChat) tabBtnChat.addEventListener('click', () => switchTab('chat'));
if (tabBtnModel) tabBtnModel.addEventListener('click', () => switchTab('model'));

// ================= PAGE PRELOADER CHOREOGRAPHY =================
function runPageLoader(onComplete) {
    const loader = document.getElementById('pageLoader');
    const bar = document.getElementById('loaderProgress');
    const statusText = document.getElementById('loaderStatusText');

    if (!loader) {
        document.body.classList.add('app-ready');
        if (onComplete) onComplete();
        return;
    }

    let finished = false;
    const finish = () => {
        if (finished) return;
        finished = true;
        if (bar) bar.style.width = '100%';
        if (statusText) statusText.textContent = 'System Ready';
        setTimeout(() => {
            loader.classList.add('loader-exit');
            document.body.classList.add('app-ready');
            setTimeout(() => {
                loader.classList.add('hidden');
                if (onComplete) onComplete();
            }, 480);
        }, 160);
    };

    const steps = [
        { delay: 80, pct: 32, text: 'Initializing Neural Engine...' },
        { delay: 320, pct: 66, text: 'Calibrating Biomarker Scaler...' },
        { delay: 600, pct: 90, text: 'Syncing Bio-Aurora Interface...' },
        { delay: 880, pct: 100, text: 'Ready' }
    ];

    steps.forEach((step, idx) => {
        setTimeout(() => {
            if (finished) return;
            if (bar) bar.style.width = `${step.pct}%`;
            if (statusText) statusText.textContent = step.text;
            if (idx === steps.length - 1) finish();
        }, step.delay);
    });

    // Hard safety fallback so loader can never get stuck
    setTimeout(finish, 2200);
}

// ================= AUTH & LOGIN DASHBOARD CONTROLLER =================
function switchAuthMode(mode) {
    const loginForm = document.getElementById('loginForm');
    const registerForm = document.getElementById('registerForm');
    const tabSignIn = document.getElementById('authTabSignIn');
    const tabRegister = document.getElementById('authTabRegister');
    clearAuthError();

    const activeCls = 'flex-1 py-2 text-xs font-bold rounded-xl bg-gradient-to-r from-brand-600 to-orchid-600 text-white shadow transition';
    const inactiveCls = 'flex-1 py-2 text-xs font-bold rounded-xl text-slate-400 hover:text-white transition';

    if (mode === 'register') {
        if (loginForm) loginForm.classList.add('hidden');
        if (registerForm) registerForm.classList.remove('hidden');
        if (tabSignIn) tabSignIn.className = inactiveCls;
        if (tabRegister) tabRegister.className = activeCls;
    } else {
        if (loginForm) loginForm.classList.remove('hidden');
        if (registerForm) registerForm.classList.add('hidden');
        if (tabSignIn) tabSignIn.className = activeCls;
        if (tabRegister) tabRegister.className = inactiveCls;
    }
}

function showAuthError(msg, hint) {
    const box = document.getElementById('authErrorBox');
    const text = document.getElementById('authErrorText');
    if (!box || !text) return;
    text.innerHTML = `<strong>${escapeHtml(msg)}</strong>${hint ? `<div class="text-rose-200/80 mt-0.5">${escapeHtml(hint)}</div>` : ''}`;
    box.classList.remove('hidden');
}

function clearAuthError() {
    const box = document.getElementById('authErrorBox');
    if (box) box.classList.add('hidden');
}

function togglePasswordVisibility(inputId, btn) {
    const input = document.getElementById(inputId);
    if (!input) return;
    const isHidden = input.type === 'password';
    input.type = isHidden ? 'text' : 'password';
    const icon = btn?.querySelector('i');
    if (icon) icon.className = isHidden ? 'fa-solid fa-eye-slash text-xs' : 'fa-solid fa-eye text-xs';
}

function fillDemoAccount(kind) {
    switchAuthMode('login');
    const emailEl = document.getElementById('loginEmail');
    const passEl = document.getElementById('loginPassword');
    if (kind === 'doctor') {
        if (emailEl) emailEl.value = 'doctor@dianet.ai';
        if (passEl) passEl.value = 'Clinic#2026';
    } else {
        if (emailEl) emailEl.value = 'patient@dianet.ai';
        if (passEl) passEl.value = 'DiaNet#2026';
    }
    clearAuthError();
}

function openLoginScreen() {
    const overlay = document.getElementById('loginOverlay');
    if (overlay) {
        clearAuthError();
        overlay.classList.remove('login-hidden');
        document.body.style.overflow = 'hidden';
    }
}

function closeLoginScreen() {
    const overlay = document.getElementById('loginOverlay');
    if (overlay) {
        overlay.classList.add('login-hidden');
        document.body.style.overflow = '';
    }
}

function handleHeaderUserClick() {
    if (authState.authenticated) {
        switchTab('dashboard');
    } else {
        openLoginScreen();
    }
}

function applyAuthenticatedUser(data) {
    authState.authenticated = Boolean(data.authenticated && data.user);
    authState.user = data.user || null;
    authState.expiresAt = data.expires_at || null;
    authState.sessionType = data.session_type || null;

    const initialsEl = document.getElementById('headerUserInitials');
    const nameEl = document.getElementById('headerUserName');

    if (authState.authenticated && authState.user) {
        if (initialsEl) initialsEl.textContent = authState.user.initials || 'U';
        if (nameEl) nameEl.textContent = authState.user.name || 'Account';
        closeLoginScreen();
        renderUserDashboard();
    } else {
        if (initialsEl) initialsEl.textContent = '?';
        if (nameEl) nameEl.textContent = 'Sign In';
    }
}

async function checkAuthSession(openOverlayIfMissing = false) {
    try {
        const res = await fetch('/api/auth/me', { credentials: 'same-origin' });
        if (!res.ok) return;
        const data = await res.json();
        applyAuthenticatedUser(data);
        if (!data.authenticated && openOverlayIfMissing) {
            openLoginScreen();
        }
    } catch (err) {
        console.error('Auth check failed:', err);
        if (openOverlayIfMissing) openLoginScreen();
    }
}

async function handleLoginSubmit(e) {
    e.preventDefault();
    clearAuthError();
    const btn = document.getElementById('loginSubmitBtn');
    const orig = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i><span>Signing In...</span>';

    try {
        const res = await fetch('/api/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'same-origin',
            body: JSON.stringify({
                email: document.getElementById('loginEmail').value.trim(),
                password: document.getElementById('loginPassword').value
            })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            const err = data.error || {};
            showAuthError(err.message || 'Sign in failed.', err.hint || '');
            return;
        }
        document.getElementById('loginPassword').value = '';
        applyAuthenticatedUser(data);
        switchTab('dashboard');
    } catch (err) {
        showAuthError('Network error while signing in.', 'Check that the server is running.');
    } finally {
        btn.disabled = false;
        btn.innerHTML = orig;
    }
}

async function handleRegisterSubmit(e) {
    e.preventDefault();
    clearAuthError();
    const btn = document.getElementById('registerSubmitBtn');
    const orig = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i><span>Creating Profile...</span>';

    try {
        const res = await fetch('/api/auth/register', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            credentials: 'same-origin',
            body: JSON.stringify({
                name: document.getElementById('regName').value.trim(),
                email: document.getElementById('regEmail').value.trim(),
                role: document.getElementById('regRole').value,
                password: document.getElementById('regPassword').value
            })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            const err = data.error || {};
            showAuthError(err.message || 'Could not create profile.', err.hint || '');
            return;
        }
        document.getElementById('regPassword').value = '';
        applyAuthenticatedUser(data);
        switchTab('dashboard');
    } catch (err) {
        showAuthError('Network error while creating account.');
    } finally {
        btn.disabled = false;
        btn.innerHTML = orig;
    }
}

async function handleGuestLogin() {
    clearAuthError();
    try {
        const res = await fetch('/api/auth/guest', {
            method: 'POST',
            credentials: 'same-origin'
        });
        const data = await res.json();
        if (res.ok) {
            applyAuthenticatedUser(data);
            switchTab('predict');
        } else {
            showAuthError('Unable to start guest session.');
        }
    } catch (err) {
        showAuthError('Network error starting guest session.');
    }
}

async function handleLogout() {
    try {
        await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
    } catch (err) {
        console.error('Logout error:', err);
    }
    applyAuthenticatedUser({ authenticated: false });
    switchTab('predict');
    openLoginScreen();
}

// ================= USER PREDICTION HISTORY & DASHBOARD =================
function getHistoryStorageKey() {
    const email = authState.user?.email || 'guest@dianet.ai';
    return `dianet_history_${email.toLowerCase()}`;
}

function loadUserHistory() {
    try {
        const raw = localStorage.getItem(getHistoryStorageKey());
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed : [];
    } catch {
        return [];
    }
}

function savePredictionToHistory(biomarkers, prediction) {
    try {
        const list = loadUserHistory();
        list.unshift({
            timestamp: new Date().toISOString(),
            biomarkers,
            percentage: prediction.percentage,
            risk_level: prediction.risk_level,
            risk_color: prediction.risk_color,
            model_version: prediction.model_version
        });
        localStorage.setItem(getHistoryStorageKey(), JSON.stringify(list.slice(0, 30)));
    } catch {
        // Ignore storage quota/private mode errors gracefully
    }
}

function loadHistoryEntry(index) {
    const list = loadUserHistory();
    const item = list[index];
    if (!item || !item.biomarkers) return;
    applyBiomarkersToForm(item.biomarkers);
    switchTab('predict');
    document.getElementById('predictionForm').requestSubmit();
}

function clearUserHistory() {
    try {
        localStorage.removeItem(getHistoryStorageKey());
    } catch {}
    renderUserDashboard();
}

function exportUserHistory() {
    const payload = {
        user: authState.user,
        exported_at: new Date().toISOString(),
        scans: loadUserHistory()
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dianet-scan-history-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
}

function renderUserDashboard() {
    const user = authState.user;
    const setText = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };

    if (user) {
        setText('dashAvatar', user.initials || 'U');
        setText('dashUserName', user.name || 'User');
        setText('dashUserEmail', user.email || '');
        setText('dashRoleBadge', user.role || 'Guest');
        setText('dashSessionType', authState.sessionType || 'demo_account');
        if (authState.expiresAt) {
            const expDate = new Date(authState.expiresAt * 1000).toLocaleString();
            setText('dashSessionMeta', `Signed in securely • Session expires ${expDate}`);
        } else {
            setText('dashSessionMeta', 'Active stateless demo session • History stored locally');
        }
    } else {
        setText('dashAvatar', '?');
        setText('dashUserName', 'Not Signed In');
        setText('dashUserEmail', 'Click Switch Account to sign in');
        setText('dashRoleBadge', 'Anonymous');
        setText('dashSessionType', 'none');
        setText('dashSessionMeta', 'Sign in to personalize your dashboard');
    }

    const history = loadUserHistory();
    setText('dashTotalScans', String(history.length));

    if (history.length > 0) {
        const latest = history[0];
        const avg = history.reduce((acc, h) => acc + (Number(h.percentage) || 0), 0) / history.length;
        setText('dashLatestRisk', `${latest.percentage}%`);
        setText('dashLatestLevel', latest.risk_level || '—');
        setText('dashAvgRisk', `${avg.toFixed(1)}%`);
    } else {
        setText('dashLatestRisk', '—');
        setText('dashLatestLevel', 'Run a scan');
        setText('dashAvgRisk', '—');
    }

    const tbody = document.getElementById('historyTableBody');
    if (tbody) {
        if (history.length === 0) {
            tbody.innerHTML = '<tr><td colspan="7" class="py-6 text-center text-slate-500">No scans recorded yet. Run a prediction to start tracking.</td></tr>';
        } else {
            tbody.innerHTML = history.slice(0, 12).map((item, idx) => {
                let badgeCls = 'text-cyan-300 bg-cyan-950/70 border-cyan-500/40';
                if (item.risk_color === 'amber') badgeCls = 'text-amber-300 bg-amber-950/70 border-amber-500/40';
                if (item.risk_color === 'rose') badgeCls = 'text-rose-300 bg-rose-950/70 border-rose-500/40';
                const dt = new Date(item.timestamp).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' });
                return `
                    <tr class="hover:bg-slate-800/35 transition">
                        <td class="py-3 pr-4 font-mono text-[11px] text-slate-300 whitespace-nowrap">${escapeHtml(dt)}</td>
                        <td class="py-3 pr-4 font-mono font-bold text-white">${escapeHtml(item.percentage)}%</td>
                        <td class="py-3 pr-4"><span class="px-2 py-0.5 rounded-full text-[10px] font-semibold border ${badgeCls}">${escapeHtml(item.risk_level)}</span></td>
                        <td class="py-3 pr-4 font-mono text-slate-300">${escapeHtml(item.biomarkers?.glucose ?? '—')} mg/dL</td>
                        <td class="py-3 pr-4 font-mono text-slate-300">${escapeHtml(item.biomarkers?.bmi ?? '—')}</td>
                        <td class="py-3 pr-4 font-mono text-[10px] text-slate-400">${escapeHtml(item.model_version || 'ANN-MLP')}</td>
                        <td class="py-3 text-right">
                            <button type="button" onclick="loadHistoryEntry(${idx})"
                                class="px-2.5 py-1 rounded-lg text-[10px] font-semibold bg-brand-950/80 hover:bg-brand-800 text-cyan-300 border border-brand-500/40 transition">
                                Load
                            </button>
                        </td>
                    </tr>
                `;
            }).join('');
        }
    }

    renderHistoryTrendChart(history);
}

function renderHistoryTrendChart(history) {
    const canvas = document.getElementById('historyTrendChart');
    if (!canvas || typeof Chart === 'undefined') return;
    const ctx = canvas.getContext('2d');

    if (historyTrendChart) {
        historyTrendChart.destroy();
    }

    const items = history.slice(0, 12).reverse();
    const labels = items.length
        ? items.map(h => new Date(h.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }))
        : ['No data'];
    const values = items.length ? items.map(h => Number(h.percentage) || 0) : [0];

    const grad = ctx.createLinearGradient(0, 0, 0, 240);
    grad.addColorStop(0, 'rgba(236, 72, 153, 0.40)');
    grad.addColorStop(0.55, 'rgba(139, 92, 246, 0.18)');
    grad.addColorStop(1, 'rgba(34, 211, 238, 0.0)');

    historyTrendChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: 'Diabetes Risk (%)',
                data: values,
                borderColor: '#f472b6',
                backgroundColor: grad,
                borderWidth: 2.5,
                fill: true,
                tension: 0.38,
                pointBackgroundColor: '#22d3ee',
                pointBorderColor: '#070611',
                pointBorderWidth: 2,
                pointRadius: 4,
                pointHoverRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: { color: 'rgba(139, 92, 246, 0.12)' },
                    ticks: { color: '#928bb8', font: { size: 10, family: 'JetBrains Mono' } }
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(139, 92, 246, 0.14)' },
                    ticks: {
                        color: '#928bb8',
                        font: { size: 10, family: 'JetBrains Mono' },
                        callback: (v) => `${v}%`
                    }
                }
            },
            plugins: {
                legend: {
                    labels: { color: '#dddaf0', font: { size: 11, family: 'Plus Jakarta Sans' } }
                }
            }
        }
    });
}

// ================= BIOMARKER INPUT SYNC & PRESETS =================
function syncSlider(id, value, unit) {
    const numInput = document.getElementById(`${id}_input`);
    const display = document.getElementById(`${id}_val_display`);
    if (numInput) numInput.value = value;
    if (display) display.textContent = `${value} ${unit}`.trim();
}

function syncNumber(id, value, unit) {
    const slider = document.getElementById(id);
    const display = document.getElementById(`${id}_val_display`);
    if (slider) slider.value = value;
    if (display) display.textContent = `${value} ${unit}`.trim();
}

const PRESETS = {
    healthy: {
        pregnancies: 1,
        glucose: 88,
        blood_pressure: 68,
        skin_thickness: 20,
        insulin: 65,
        bmi: 21.8,
        diabetes_pedigree_function: 0.22,
        age: 25
    },
    borderline: {
        pregnancies: 3,
        glucose: 118,
        blood_pressure: 82,
        skin_thickness: 28,
        insulin: 120,
        bmi: 28.5,
        diabetes_pedigree_function: 0.45,
        age: 42
    },
    high_risk: {
        pregnancies: 6,
        glucose: 172,
        blood_pressure: 88,
        skin_thickness: 35,
        insulin: 210,
        bmi: 36.2,
        diabetes_pedigree_function: 0.88,
        age: 52
    }
};

function applyBiomarkersToForm(data) {
    for (const [field, val] of Object.entries(data)) {
        const slider = document.getElementById(field);
        const input = document.getElementById(`${field}_input`) || slider;
        const display = document.getElementById(`${field}_val_display`);

        if (slider) slider.value = val;
        if (input) input.value = val;

        let unit = '';
        if (field === 'glucose') unit = 'mg/dL';
        else if (field === 'bmi') unit = 'kg/m²';
        else if (field === 'blood_pressure') unit = 'mm Hg';
        else if (field === 'age') unit = 'yrs';
        else if (field === 'insulin') unit = 'µU/mL';

        if (display) display.textContent = `${val} ${unit}`.trim();
    }
}

function loadPreset(key) {
    const data = PRESETS[key];
    if (!data) return;
    applyBiomarkersToForm(data);
    document.getElementById('predictionForm').requestSubmit();
}

// ================= PREDICTION SUBMISSION & ANIMATED GAUGE =================
function animateRiskCounter(targetValue) {
    const el = document.getElementById('probabilityText');
    if (!el) return;
    if (riskCounterRaf) cancelAnimationFrame(riskCounterRaf);

    const startValue = lastDisplayedRiskPct;
    const duration = 680;
    const startTime = performance.now();

    const step = (now) => {
        const progress = Math.min(1, (now - startTime) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = startValue + (targetValue - startValue) * eased;
        el.textContent = `${current.toFixed(1)}%`;
        if (progress < 1) {
            riskCounterRaf = requestAnimationFrame(step);
        } else {
            lastDisplayedRiskPct = targetValue;
            el.textContent = `${targetValue}%`;
        }
    };
    riskCounterRaf = requestAnimationFrame(step);
}

document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const submitBtn = document.getElementById('submitBtn');
    const originalBtnHtml = submitBtn.innerHTML;
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> <span>Computing Neural Network...</span>';

    const payload = {
        pregnancies: parseInt(document.getElementById('pregnancies').value, 10) || 0,
        glucose: parseFloat(document.getElementById('glucose').value),
        blood_pressure: parseFloat(document.getElementById('blood_pressure').value),
        skin_thickness: parseFloat(document.getElementById('skin_thickness').value) || 0,
        insulin: parseFloat(document.getElementById('insulin').value) || 0,
        bmi: parseFloat(document.getElementById('bmi').value),
        diabetes_pedigree_function: parseFloat(document.getElementById('diabetes_pedigree_function').value),
        age: parseInt(document.getElementById('age').value, 10)
    };

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const res = await response.json();
        latestBiomarkers = payload;
        latestPrediction = res;
        renderPredictionResults(res);
        updateContextSnapshot();

        if (!isInitialPresetLoad) {
            savePredictionToHistory(payload, res);
            renderUserDashboard();
        }
        isInitialPresetLoad = false;
    } catch (err) {
        console.error('Prediction failed:', err);
        alert('Failed to process prediction. Please verify inputs and ensure the model is loaded.');
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = originalBtnHtml;
    }
});

function renderPredictionResults(data) {
    const { percentage, risk_level, risk_color, confidence_score, features_analysis, recommendations } = data;

    // 1. Update Animated SVG Gauge with Aurora Gradients
    const gaugeCircle = document.getElementById('gaugeCircle');
    const circumference = 314.16;
    const offset = circumference - (circumference * percentage) / 100;
    if (gaugeCircle) gaugeCircle.style.strokeDashoffset = offset;
    animateRiskCounter(percentage);

    // 2. Bio-Aurora semantic palette mapping
    let strokePaint = 'url(#gaugeGradLow)';
    let badgeBg = 'bg-cyan-950/80 text-cyan-300 border-cyan-500/45';
    let cardGlow = 'glow-emerald';

    if (risk_color === 'amber') {
        strokePaint = 'url(#gaugeGradMod)';
        badgeBg = 'bg-amber-950/80 text-amber-300 border-amber-500/45';
        cardGlow = 'glow-amber';
    } else if (risk_color === 'rose') {
        strokePaint = 'url(#gaugeGradHigh)';
        badgeBg = 'bg-rose-950/80 text-rose-300 border-rose-500/45';
        cardGlow = 'glow-rose';
    }

    if (gaugeCircle) gaugeCircle.setAttribute('stroke', strokePaint);

    // 3. Result Summary Card
    const resultCard = document.getElementById('resultCard');
    if (resultCard) {
        resultCard.className = `aurora-card rounded-3xl p-6 relative overflow-hidden transition-all duration-300 ${cardGlow}`;
    }

    const riskBadge = document.getElementById('riskBadge');
    if (riskBadge) {
        riskBadge.className = `px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider border ${badgeBg}`;
        riskBadge.textContent = risk_level;
    }

    const modelTag = document.getElementById('modelTag');
    if (modelTag && data.model_version) {
        modelTag.textContent = data.model_version;
    }

    const resultTitle = document.getElementById('resultTitle');
    const resultDescription = document.getElementById('resultDescription');
    const confidenceText = document.getElementById('confidenceText');
    if (confidenceText) confidenceText.textContent = `${confidence_score}%`;

    if (risk_level === 'Low Risk') {
        resultTitle.textContent = 'Low Diabetes Likelihood';
        resultDescription.textContent = 'Neural network outputs a low probability score. Biomarkers are predominantly within healthy metabolic limits.';
    } else if (risk_level === 'Moderate Risk') {
        resultTitle.textContent = 'Borderline / Moderate Risk';
        resultDescription.textContent = 'The neural network detected metabolic markers approaching pre-diabetic thresholds. Lifestyle intervention is recommended.';
    } else {
        resultTitle.textContent = 'High Diabetes Risk Detected';
        resultDescription.textContent = 'Critical biomarker elevations detected by neural network layers. Further diagnostic evaluation (HbA1c / OGTT) is strongly indicated.';
    }

    // 4. Biomarker Status List
    const featureList = document.getElementById('featureList');
    if (featureList) {
        featureList.innerHTML = features_analysis.map(f => {
            let tagColor = 'text-cyan-300 bg-cyan-950/60 border-cyan-500/40';
            if (f.impact === 'Moderate') tagColor = 'text-amber-300 bg-amber-950/60 border-amber-500/40';
            if (f.impact === 'High') tagColor = 'text-rose-300 bg-rose-950/60 border-rose-500/40';

            return `
                <div class="p-2.5 rounded-xl bg-slate-950/55 border border-brand-500/18 flex items-center justify-between gap-2">
                    <div>
                        <span class="font-semibold text-slate-100">${escapeHtml(f.name)}</span>
                        <div class="text-[10px] font-mono text-slate-400">${escapeHtml(f.value)} ${escapeHtml(f.unit)} • Optimal: ${escapeHtml(f.optimal_range)}</div>
                    </div>
                    <span class="px-2 py-0.5 rounded-md text-[10px] font-semibold border whitespace-nowrap ${tagColor}">
                        ${escapeHtml(f.status)}
                    </span>
                </div>
            `;
        }).join('');
    }

    // 5. Recommendations
    const recsList = document.getElementById('recommendationsList');
    if (recsList) {
        recsList.innerHTML = recommendations.map(rec => `
            <li class="flex items-start space-x-2.5">
                <i class="fa-solid fa-sparkles text-cyan-400 mt-1 shrink-0 text-xs"></i>
                <span>${escapeHtml(rec)}</span>
            </li>
        `).join('');
    }

    // 6. Radar Chart
    updateBiomarkerChart(features_analysis);
}

function updateBiomarkerChart(features) {
    const canvas = document.getElementById('biomarkerChart');
    if (!canvas || typeof Chart === 'undefined') return;
    const ctx = canvas.getContext('2d');

    const ceilings = {
        'Fasting Glucose': 200,
        'Diastolic Blood Pressure': 120,
        'Body Mass Index (BMI)': 50,
        'Serum Insulin': 300,
        'Genetic Pedigree Score': 2.0,
        'Age Factor': 80
    };

    const labels = features.map(f => f.name.replace(' (BMI)', '').replace('Diastolic ', ''));
    const values = features.map(f => {
        const ceiling = ceilings[f.name] || 100;
        return Math.min(100, Math.round((f.value / ceiling) * 100));
    });

    const baseline = [50, 60, 45, 30, 25, 40];

    if (biomarkerChart) biomarkerChart.destroy();

    biomarkerChart = new Chart(ctx, {
        type: 'radar',
        data: {
            labels,
            datasets: [
                {
                    label: 'Patient Level (%)',
                    data: values,
                    backgroundColor: 'rgba(236, 72, 153, 0.22)',
                    borderColor: 'rgba(244, 114, 182, 0.95)',
                    pointBackgroundColor: '#ec4899',
                    pointBorderColor: '#070611',
                    borderWidth: 2,
                    pointRadius: 3.5
                },
                {
                    label: 'Optimal Baseline (%)',
                    data: baseline,
                    backgroundColor: 'rgba(34, 211, 238, 0.12)',
                    borderColor: 'rgba(34, 211, 238, 0.65)',
                    borderDash: [4, 4],
                    borderWidth: 1.5,
                    pointBackgroundColor: '#22d3ee',
                    pointRadius: 2
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    angleLines: { color: 'rgba(139, 92, 246, 0.22)' },
                    grid: { color: 'rgba(139, 92, 246, 0.22)' },
                    pointLabels: {
                        color: '#c4b5fd',
                        font: { size: 10, family: 'Plus Jakarta Sans' }
                    },
                    ticks: { display: false, maxTicksLimit: 5 },
                    suggestedMin: 0,
                    suggestedMax: 100
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: '#dddaf0',
                        font: { size: 10 },
                        boxWidth: 12
                    }
                }
            }
        }
    });
}

// ================= MODEL METRICS =================
async function fetchModelMetrics() {
    try {
        const res = await fetch('/api/model-info');
        if (!res.ok) return;
        const data = await res.json();

        if (data.accuracy != null) document.getElementById('metricAccuracy').textContent = `${(data.accuracy * 100).toFixed(1)}%`;
        if (data.roc_auc != null) document.getElementById('metricRocAuc').textContent = data.roc_auc.toFixed(3);
        if (data.precision != null) document.getElementById('metricPrecision').textContent = `${(data.precision * 100).toFixed(1)}%`;
        if (data.f1_score != null) document.getElementById('metricF1').textContent = data.f1_score.toFixed(3);
        if (data.engine) document.getElementById('engineBadge').textContent = data.engine;

        if (data.confusion_matrix) {
            const [[tn, fp], [fn, tp]] = data.confusion_matrix;
            document.getElementById('cmTN').textContent = tn;
            document.getElementById('cmFP').textContent = fp;
            document.getElementById('cmFN').textContent = fn;
            document.getElementById('cmTP').textContent = tp;
        }

        if (data.feature_importance) {
            const container = document.getElementById('importanceBars');
            const entries = Object.entries(data.feature_importance).sort((a, b) => b[1] - a[1]);
            const maxVal = Math.max(...entries.map(e => e[1]), 0.0001);

            container.innerHTML = entries.map(([feat, score]) => {
                const pct = Math.round((score / maxVal) * 100);
                return `
                    <div class="space-y-1">
                        <div class="flex justify-between text-[11px] text-slate-300">
                            <span>${escapeHtml(feat)}</span>
                            <span class="font-mono text-cyan-300">${(score * 100).toFixed(1)}%</span>
                        </div>
                        <div class="w-full bg-slate-950/90 rounded-full h-2 overflow-hidden border border-brand-500/20">
                            <div class="bg-gradient-to-r from-brand-500 via-orchid-500 to-cyan-400 h-2 rounded-full transition-all duration-700" style="width: ${pct}%"></div>
                        </div>
                    </div>
                `;
            }).join('');
        }
    } catch (err) {
        console.error('Failed to load model metrics:', err);
    }
}

// ================= CHATGPT API CHATBOT CONTROLLER =================
const chatState = {
    messages: [],
    isSending: false,
    status: null,
    selectedModel: 'gpt-4o-mini',
    drawerOpen: false,
    sessionApiKey: '' // Kept strictly in JS memory for this tab only
};

function isServerKeyConfigured() {
    return Boolean(chatState.status?.configured);
}

function isLiveOpenAIActive() {
    return isServerKeyConfigured() || Boolean(chatState.sessionApiKey);
}

function getActiveKeySource() {
    if (isServerKeyConfigured()) return chatState.status?.key_source || 'server_env';
    if (chatState.sessionApiKey) return 'session_header';
    return 'not_set';
}

function escapeHtml(text) {
    return String(text ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function formatInlineMarkdown(escapedText) {
    const inlineCodes = [];
    // Protect inline code spans first so *, **, or []() inside code are never parsed
    let out = escapedText.replace(/`([^`\n]+)`/g, (_, code) => {
        const idx = inlineCodes.length;
        inlineCodes.push(`<code>${code}</code>`);
        return `@@INLINECODE_${idx}@@`;
    });
    // Safe https/http links only
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Bold
    out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    // Italic (avoid matching inside already-escaped tags or multiplication spaces)
    out = out.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>');
    // Restore inline code spans
    out = out.replace(/@@INLINECODE_(\d+)@@/g, (_, idx) => inlineCodes[parseInt(idx, 10)] || '');
    return out;
}

function renderSafeMarkdown(rawText) {
    const codeBlocks = [];
    const textWithPlaceholders = String(rawText ?? '').replace(/```[\w-]*\n?([\s\S]*?)```/g, (_, code) => {
        const idx = codeBlocks.length;
        codeBlocks.push(`<pre><code>${escapeHtml(code.replace(/\n$/, ''))}</code></pre>`);
        return `\n@@CODEBLOCK_${idx}@@\n`;
    });

    const lines = textWithPlaceholders.split('\n');
    const htmlParts = [];
    let listType = null;

    const closeList = () => {
        if (listType) {
            htmlParts.push(`</${listType}>`);
            listType = null;
        }
    };

    for (const rawLine of lines) {
        const trimmed = rawLine.trimEnd().trim();

        const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
        if (codeMatch) {
            closeList();
            htmlParts.push(codeBlocks[parseInt(codeMatch[1], 10)]);
            continue;
        }

        if (!trimmed) {
            closeList();
            continue;
        }

        const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
        if (headingMatch) {
            closeList();
            const level = Math.min(4, headingMatch[1].length);
            htmlParts.push(`<h${level}>${formatInlineMarkdown(escapeHtml(headingMatch[2]))}</h${level}>`);
            continue;
        }

        const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
        if (ulMatch) {
            if (listType !== 'ul') {
                closeList();
                htmlParts.push('<ul>');
                listType = 'ul';
            }
            htmlParts.push(`<li>${formatInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
            continue;
        }

        const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
        if (olMatch) {
            if (listType !== 'ol') {
                closeList();
                htmlParts.push('<ol>');
                listType = 'ol';
            }
            htmlParts.push(`<li>${formatInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
            continue;
        }

        closeList();
        htmlParts.push(`<p>${formatInlineMarkdown(escapeHtml(trimmed))}</p>`);
    }

    closeList();
    return htmlParts.join('');
}

function setStatusDot(el, state) {
    if (!el) return;
    el.className = el.className.replace(/\bbg-(slate|cyan|emerald|amber|rose)-\d+\b/g, '').trim();
    if (state === 'connected') {
        el.classList.add('bg-cyan-400');
        el.title = 'Live ChatGPT API Connected';
    } else if (state === 'guide') {
        el.classList.add('bg-amber-400');
        el.title = 'Built-in DiaNet Guide active (add OpenAI key for live ChatGPT)';
    } else {
        el.classList.add('bg-slate-500');
        el.title = 'Checking ChatGPT API status';
    }
}

function syncChatConnectionUI() {
    const serverConfigured = isServerKeyConfigured();
    const liveActive = isLiveOpenAIActive();
    const keySource = getActiveKeySource();
    const dotState = liveActive ? 'connected' : 'guide';

    setStatusDot(document.getElementById('navChatStatusDot'), dotState);
    setStatusDot(document.getElementById('drawerStatusDot'), dotState);
    setStatusDot(document.getElementById('floatingStatusDot'), dotState);

    const badge = document.getElementById('chatStatusBadge');
    if (badge) {
        if (serverConfigured) {
            badge.className = 'px-2.5 py-0.5 rounded-full text-xs font-semibold bg-cyan-950/70 text-cyan-300 border border-cyan-500/45 flex items-center gap-1.5';
            badge.innerHTML = '<span class="w-1.5 h-1.5 rounded-full bg-cyan-400"></span> Live ChatGPT API Connected';
        } else if (chatState.sessionApiKey) {
            badge.className = 'px-2.5 py-0.5 rounded-full text-xs font-semibold bg-cyan-950/70 text-cyan-300 border border-cyan-500/45 flex items-center gap-1.5';
            badge.innerHTML = '<span class="w-1.5 h-1.5 rounded-full bg-cyan-400"></span> Live API (Session Key)';
        } else {
            badge.className = 'px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-950/70 text-amber-300 border border-amber-500/45 flex items-center gap-1.5';
            badge.innerHTML = '<span class="w-1.5 h-1.5 rounded-full bg-amber-400"></span> Built-in Guide Active';
        }
    }

    const keySourceBadge = document.getElementById('apiKeySourceBadge');
    if (keySourceBadge) {
        keySourceBadge.textContent = keySource;
        keySourceBadge.className = liveActive
            ? 'text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-950/70 text-cyan-300 border border-cyan-500/45'
            : 'text-[10px] font-mono px-2 py-0.5 rounded bg-amber-950/70 text-amber-300 border border-amber-500/45';
    }

    const setupCard = document.getElementById('apiSetupCard');
    if (setupCard) setupCard.classList.toggle('hidden', serverConfigured);

    const clearBtn = document.getElementById('clearSessionKeyBtn');
    if (clearBtn) clearBtn.classList.toggle('hidden', !chatState.sessionApiKey);

    const sessionText = document.getElementById('sessionKeyStatusText');
    if (sessionText) {
        sessionText.innerHTML = chatState.sessionApiKey
            ? '<span class="text-cyan-300 font-semibold"><i class="fa-solid fa-circle-check mr-1"></i>Session key loaded in browser memory.</span> Sent securely via <code class="font-mono text-slate-300">X-OpenAI-API-Key</code> and cleared on refresh.'
            : 'Stored in memory only (cleared on refresh). Sent over HTTPS via <code class="font-mono text-slate-300">X-OpenAI-API-Key</code> — never logged or saved on disk.';
    }

    const subtitle = document.getElementById('chatHeaderSubtitle');
    if (subtitle) {
        subtitle.innerHTML = liveActive
            ? 'Responses fetched live from OpenAI ChatGPT API via <code class="font-mono text-slate-300">/api/chat</code>'
            : 'Built-in DiaNet Guide active &bull; Add OpenAI key for live ChatGPT via <code class="font-mono text-slate-300">/api/chat</code>';
    }

    updateActiveModelLabels(chatState.selectedModel);
    renderChatMessages();
}

function applySessionApiKey() {
    const input = document.getElementById('sessionApiKeyInput');
    if (!input) return;
    const raw = input.value.trim();
    if (!raw || raw.length < 10) {
        const sessionText = document.getElementById('sessionKeyStatusText');
        if (sessionText) {
            sessionText.innerHTML = '<span class="text-rose-300">Please enter a valid OpenAI API key (starts with <code>sk-</code>).</span>';
        }
        return;
    }
    chatState.sessionApiKey = raw;
    input.value = '';
    syncChatConnectionUI();
}

function clearSessionApiKey() {
    chatState.sessionApiKey = '';
    const input = document.getElementById('sessionApiKeyInput');
    if (input) input.value = '';
    syncChatConnectionUI();
}

function openApiSetupPanel() {
    switchTab('chat');
    setTimeout(() => {
        const card = document.getElementById('apiSetupCard');
        const input = document.getElementById('sessionApiKeyInput');
        if (card && !card.classList.contains('hidden')) {
            card.scrollIntoView({ behavior: 'smooth', block: 'center' });
            card.classList.add('ring-2', 'ring-amber-400');
            setTimeout(() => card.classList.remove('ring-2', 'ring-amber-400'), 1800);
        }
        if (input) input.focus({ preventScroll: true });
    }, 120);
}

async function fetchChatStatus() {
    try {
        const res = await fetch('/api/chat/status');
        if (!res.ok) throw new Error(`Status HTTP ${res.status}`);
        const status = await res.json();
        chatState.status = status;

        const setText = (id, val) => {
            const el = document.getElementById(id);
            if (el && val !== undefined && val !== null) el.textContent = val;
        };

        setText('apiProvider', status.provider);
        setText('apiVersion', status.api_version);
        setText('apiEndpoint', status.endpoint);
        setText('apiProxyEndpoint', `POST ${status.proxy_endpoint}`);
        setText('apiMaxTokens', status.max_completion_tokens);
        setText('apiTemperature', status.temperature);
        setText('apiTimeout', `${status.timeout_seconds}s`);

        const docsLink = document.getElementById('apiDocsLink');
        if (docsLink && status.setup_docs_url) docsLink.href = status.setup_docs_url;

        const featuresList = document.getElementById('apiFeaturesList');
        if (featuresList && Array.isArray(status.features)) {
            featuresList.innerHTML = status.features
                .map(feat => `<li class="flex items-start gap-1.5"><i class="fa-solid fa-check text-cyan-400 mt-0.5 text-[10px]"></i><span>${escapeHtml(feat)}</span></li>`)
                .join('');
        }

        const select = document.getElementById('chatModelSelect');
        if (select && Array.isArray(status.available_models)) {
            const prev = chatState.selectedModel && status.available_models.includes(chatState.selectedModel)
                ? chatState.selectedModel
                : status.default_model;
            select.innerHTML = status.available_models
                .map(m => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`)
                .join('');
            select.value = prev;
            chatState.selectedModel = prev;
        }

        syncChatConnectionUI();
    } catch (err) {
        console.error('Failed to check ChatGPT API status:', err);
    }
}

function updateActiveModelLabels(modelName) {
    const headerModel = document.getElementById('chatHeaderModel');
    const drawerModel = document.getElementById('drawerModelLabel');
    if (headerModel) headerModel.textContent = modelName;
    if (drawerModel) {
        drawerModel.textContent = isLiveOpenAIActive()
            ? `ChatGPT API • ${modelName}`
            : 'Built-in Guide • Ready';
    }
}

function updateContextSnapshot() {
    const box = document.getElementById('contextSnapshotBox');
    const toggle = document.getElementById('shareContextToggle');
    if (!box) return;

    if (toggle && !toggle.checked) {
        box.innerHTML = '<span class="text-slate-500">Patient context sharing is paused. Only your chat messages are sent to the ChatGPT API.</span>';
        return;
    }

    if (!latestBiomarkers || !latestPrediction) {
        box.innerHTML = '<span class="text-slate-400">Run a prediction on the Predictor tab to attach biomarkers &amp; risk score.</span>';
        return;
    }

    let riskColorClass = 'text-cyan-300';
    if (latestPrediction.risk_color === 'amber') riskColorClass = 'text-amber-300';
    if (latestPrediction.risk_color === 'rose') riskColorClass = 'text-rose-300';

    box.innerHTML = `
        <div class="flex items-center justify-between font-semibold">
            <span class="text-slate-200">Risk Prediction</span>
            <span class="${riskColorClass}">${escapeHtml(latestPrediction.percentage)}% (${escapeHtml(latestPrediction.risk_level)})</span>
        </div>
        <div class="grid grid-cols-2 gap-x-3 gap-y-0.5 text-[10px] font-mono text-slate-400 pt-1">
            <span>Glucose: <strong class="text-slate-200">${escapeHtml(latestBiomarkers.glucose)}</strong></span>
            <span>BMI: <strong class="text-slate-200">${escapeHtml(latestBiomarkers.bmi)}</strong></span>
            <span>BP: <strong class="text-slate-200">${escapeHtml(latestBiomarkers.blood_pressure)}</strong></span>
            <span>Insulin: <strong class="text-slate-200">${escapeHtml(latestBiomarkers.insulin)}</strong></span>
            <span>Age: <strong class="text-slate-200">${escapeHtml(latestBiomarkers.age)}</strong></span>
            <span>Pedigree: <strong class="text-slate-200">${escapeHtml(latestBiomarkers.diabetes_pedigree_function)}</strong></span>
        </div>
    `;
}

function updateTelemetryPanel(data) {
    const setText = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };
    setText('telemetryModel', data.model || '—');
    setText('telemetryLatency', typeof data.latency_ms === 'number' ? `${data.latency_ms} ms` : '—');
    const usage = data.usage || {};
    setText('telemetryTokensBreakdown', `${usage.prompt_tokens ?? '—'} / ${usage.completion_tokens ?? '—'}`);
    setText('telemetryTotalTokens', `${usage.total_tokens ?? '—'}`);
    setText('telemetryFinishReason', data.finish_reason || '—');
    setText('telemetryResponseId', data.response_id ? `${String(data.response_id).slice(0, 14)}…` : '—');
}

function buildWelcomeHtml(compact = false) {
    const liveActive = isLiveOpenAIActive();
    const statusBanner = !liveActive
        ? `<div class="mt-3 p-3 rounded-xl bg-amber-950/35 border border-amber-500/40 text-left text-[11px] text-amber-100/90 leading-relaxed space-y-1.5">
                <div>
                    <i class="fa-solid fa-circle-info text-amber-400 mr-1"></i>
                    <strong>Built-in DiaNet Guide is ready right now</strong> (no key needed) to explain your risk score, biomarkers, lab tests, lifestyle steps, and neural network metrics.
                </div>
                <div class="text-slate-300">
                    For live <strong>ChatGPT API</strong> answers, click
                    <button type="button" onclick="openApiSetupPanel()" class="font-semibold text-cyan-300 hover:text-orchid-300 underline underline-offset-2">API Details</button>
                    to enter a session-only key or set <code class="font-mono text-amber-300">OPENAI_API_KEY</code> on Vercel.
                </div>
           </div>`
        : '';

    return `
        <div class="flex flex-col items-center justify-center text-center ${compact ? 'py-5 px-3' : 'py-10 px-6'}">
            <div class="${compact ? 'w-11 h-11' : 'w-14 h-14'} rounded-2xl bg-gradient-to-tr from-brand-600/35 via-orchid-500/25 to-cyan-400/20 border border-brand-500/45 flex items-center justify-center mb-3 shadow-lg">
                <i class="fa-solid fa-robot text-cyan-300 ${compact ? 'text-lg' : 'text-2xl'}"></i>
            </div>
            <h4 class="font-display ${compact ? 'text-sm' : 'text-base'} font-bold text-white">DiaNet AI Health Assistant</h4>
            <p class="${compact ? 'text-[11px]' : 'text-xs'} text-slate-400 mt-1.5 max-w-md leading-relaxed">
                Ask anything about your diabetes risk prediction, biomarkers, nutrition, screening tests (HbA1c, OGTT), or the DiaNet neural network powered by the OpenAI ChatGPT API.
            </p>
            ${statusBanner}
        </div>
    `;
}

function renderMessageListHtml(compact = false) {
    if (chatState.messages.length === 0 && !chatState.isSending) {
        return buildWelcomeHtml(compact);
    }

    const parts = chatState.messages.map((msg) => {
        if (msg.role === 'user') {
            return `
                <div class="flex justify-end chat-msg-enter">
                    <div class="max-w-[85%] rounded-2xl rounded-tr-sm px-4 py-2.5 bg-gradient-to-r from-brand-600 to-orchid-600 text-white shadow-md ${compact ? 'text-xs' : 'text-sm'} leading-relaxed whitespace-pre-wrap break-words">${escapeHtml(msg.content)}</div>
                </div>
            `;
        }

        if (msg.isError) {
            const isSetup = msg.code === 'API_KEY_NOT_CONFIGURED';
            const borderCls = isSetup ? 'border-amber-500/50 bg-amber-950/35' : 'border-rose-500/50 bg-rose-950/35';
            const iconCls = isSetup ? 'fa-key text-amber-400' : 'fa-circle-exclamation text-rose-400';
            const titleCls = isSetup ? 'text-amber-300' : 'text-rose-300';
            const titleText = isSetup ? 'ChatGPT API Key Required' : `ChatGPT API Error (${escapeHtml(msg.code || 'ERROR')})`;

            return `
                <div class="flex items-start gap-2.5 chat-msg-enter">
                    <div class="w-7 h-7 rounded-lg bg-slate-800 border border-slate-700 flex items-center justify-center shrink-0 mt-0.5">
                        <i class="fa-solid ${iconCls} text-xs"></i>
                    </div>
                    <div class="max-w-[88%] rounded-2xl rounded-tl-sm px-4 py-3 border ${borderCls} space-y-1.5 ${compact ? 'text-[11px]' : 'text-xs'}">
                        <div class="font-bold ${titleCls}">${titleText}</div>
                        <p class="text-slate-200 leading-relaxed">${escapeHtml(msg.content)}</p>
                        ${msg.hint ? `<p class="text-slate-400 leading-relaxed">${escapeHtml(msg.hint)}</p>` : ''}
                        <button type="button" onclick="openApiSetupPanel()" class="inline-flex items-center gap-1 text-cyan-300 hover:text-orchid-300 font-semibold underline underline-offset-2 pt-0.5">Open API Details</button>
                    </div>
                </div>
            `;
        }

        const meta = msg.meta || {};
        const isLocalGuide = meta.source === 'local_fallback';
        const avatarBg = isLocalGuide
            ? 'bg-amber-900/60 border border-amber-500/45'
            : 'bg-gradient-to-tr from-brand-600 via-orchid-500 to-cyan-400';
        const avatarIcon = isLocalGuide ? 'fa-book-medical text-amber-300' : 'fa-robot text-white';

        let metaHtml = '';
        if (isLocalGuide) {
            metaHtml = `
                <div class="px-1 flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-amber-300/80">
                    <span class="inline-flex items-center gap-1"><span class="w-1.5 h-1.5 rounded-full bg-amber-400"></span>Built-in Guide</span>
                    <span class="text-slate-600">&bull;</span>
                    <span class="text-slate-400">Not live ChatGPT</span>
                    <span class="text-slate-600">&bull;</span>
                    <button type="button" onclick="openApiSetupPanel()" class="text-cyan-300 hover:text-orchid-300 underline underline-offset-2">Connect API Key</button>
                </div>
            `;
        } else {
            const tokenLabel = meta.usage?.total_tokens != null ? `${meta.usage.total_tokens} tokens` : null;
            const metaItems = [
                meta.model ? escapeHtml(meta.model) : null,
                typeof meta.latency_ms === 'number' ? `${meta.latency_ms} ms` : null,
                tokenLabel,
                meta.context_used ? 'patient context included' : null
            ].filter(Boolean);
            metaHtml = metaItems.length
                ? `<div class="px-1 text-[10px] font-mono text-slate-400">${metaItems.join(' • ')}</div>`
                : '';
        }

        return `
            <div class="flex items-start gap-2.5 chat-msg-enter">
                <div class="w-7 h-7 rounded-lg ${avatarBg} flex items-center justify-center shrink-0 mt-0.5 shadow-sm">
                    <i class="fa-solid ${avatarIcon} text-[11px]"></i>
                </div>
                <div class="max-w-[88%] space-y-1">
                    <div class="rounded-2xl rounded-tl-sm px-4 py-3 bg-slate-950/75 border ${isLocalGuide ? 'border-amber-600/35' : 'border-brand-500/30'} text-slate-200 shadow-sm chat-prose ${compact ? 'text-xs' : 'text-sm'}">${renderSafeMarkdown(msg.content)}</div>
                    ${metaHtml}
                </div>
            </div>
        `;
    });

    if (chatState.isSending) {
        const waitingText = isLiveOpenAIActive()
            ? 'Querying ChatGPT API...'
            : 'Analyzing biomarkers with DiaNet Guide...';
        parts.push(`
            <div class="flex items-start gap-2.5 chat-msg-enter">
                <div class="w-7 h-7 rounded-lg bg-gradient-to-tr from-brand-600 via-orchid-500 to-cyan-400 flex items-center justify-center shrink-0 mt-0.5 shadow-sm">
                    <i class="fa-solid fa-robot text-white text-[11px]"></i>
                </div>
                <div class="rounded-2xl rounded-tl-sm px-4 py-3 bg-slate-950/75 border border-brand-500/30 flex items-center gap-1.5">
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="text-[11px] text-slate-300 ml-1.5">${waitingText}</span>
                </div>
            </div>
        `);
    }

    return parts.join('');
}

function renderChatMessages() {
    const mainBox = document.getElementById('chatMessages');
    const drawerBox = document.getElementById('drawerMessages');
    if (mainBox) mainBox.innerHTML = renderMessageListHtml(false);
    if (drawerBox) drawerBox.innerHTML = renderMessageListHtml(true);
    scrollChatToBottom();
}

function scrollChatToBottom() {
    for (const id of ['chatMessages', 'drawerMessages']) {
        const el = document.getElementById(id);
        if (el) el.scrollTop = el.scrollHeight;
    }
}

function setChatInputsDisabled(disabled) {
    for (const id of ['chatSendBtn', 'drawerSendBtn']) {
        const btn = document.getElementById(id);
        if (btn) btn.disabled = disabled;
    }
}

async function sendChatMessage(rawText) {
    const content = String(rawText ?? '').trim();
    if (!content || chatState.isSending) return;

    chatState.messages.push({ role: 'user', content });
    chatState.isSending = true;
    setChatInputsDisabled(true);
    renderChatMessages();

    const includeContextToggle = document.getElementById('shareContextToggle');
    const includeContext = includeContextToggle ? includeContextToggle.checked : true;

    const historyPayload = chatState.messages
        .filter(m => !m.isError && (m.role === 'user' || m.role === 'assistant'))
        .slice(-20)
        .map(m => ({ role: m.role, content: m.content }));

    const requestBody = {
        messages: historyPayload,
        model: chatState.selectedModel || undefined,
        include_context: includeContext,
        allow_fallback: true,
        patient_context: includeContext && (latestBiomarkers || latestPrediction)
            ? {
                biomarkers: latestBiomarkers || null,
                prediction: latestPrediction || null
            }
            : null
    };

    const headers = { 'Content-Type': 'application/json' };
    if (!isServerKeyConfigured() && chatState.sessionApiKey) {
        headers['X-OpenAI-API-Key'] = chatState.sessionApiKey;
    }

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers,
            body: JSON.stringify(requestBody)
        });

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            const errObj = data.error || {};
            chatState.messages.push({
                role: 'assistant',
                isError: true,
                code: errObj.code || `HTTP_${response.status}`,
                content: errObj.message || `Server returned status ${response.status}.`,
                hint: errObj.hint || null
            });
            return;
        }

        chatState.messages.push({
            role: 'assistant',
            content: data.reply,
            meta: {
                source: data.source || 'openai',
                key_source: data.key_source,
                model: data.model,
                latency_ms: data.latency_ms,
                usage: data.usage,
                context_used: data.context_used,
                finish_reason: data.finish_reason,
                response_id: data.response_id
            }
        });
        updateTelemetryPanel(data);
    } catch (err) {
        console.error('Chat request failed:', err);
        chatState.messages.push({
            role: 'assistant',
            isError: true,
            code: 'NETWORK_ERROR',
            content: 'Unable to reach the DiaNet backend /api/chat endpoint.',
            hint: 'Check that the server is running and try again.'
        });
    } finally {
        chatState.isSending = false;
        setChatInputsDisabled(false);
        renderChatMessages();
    }
}

function sendSuggestedPrompt(text) {
    if (chatState.isSending) return;
    sendChatMessage(text);
}

function clearChatConversation() {
    if (chatState.isSending) return;
    chatState.messages = [];
    renderChatMessages();
}

function toggleChatDrawer(forceState) {
    const drawer = document.getElementById('chatDrawer');
    const icon = document.getElementById('floatingChatIcon');
    if (!drawer) return;

    const nextState = typeof forceState === 'boolean' ? forceState : !chatState.drawerOpen;
    chatState.drawerOpen = nextState;

    drawer.classList.toggle('drawer-open', nextState);
    drawer.classList.toggle('drawer-closed', !nextState);
    if (icon) icon.className = nextState ? 'fa-solid fa-xmark text-xl' : 'fa-solid fa-comments text-xl';
    if (nextState) {
        renderChatMessages();
        const input = document.getElementById('drawerChatInput');
        if (input) setTimeout(() => input.focus(), 120);
    }
}

function openFullChatView() {
    switchTab('chat');
}

function askAIAboutCurrentResult() {
    switchTab('chat');
    if (latestPrediction && latestBiomarkers) {
        const prompt = `Please explain my current DiaNet diabetes risk prediction (${latestPrediction.percentage}%, ${latestPrediction.risk_level}) based on my biomarkers (Glucose ${latestBiomarkers.glucose} mg/dL, BMI ${latestBiomarkers.bmi}, BP ${latestBiomarkers.blood_pressure} mm Hg, Insulin ${latestBiomarkers.insulin} µU/mL, Age ${latestBiomarkers.age}) and share practical next steps to discuss with a doctor.`;
        sendChatMessage(prompt);
    } else {
        sendChatMessage('How can I interpret my DiaNet diabetes risk score and clinical biomarkers?');
    }
}

function bindChatComposer(formId, inputId, charCountId) {
    const form = document.getElementById(formId);
    const input = document.getElementById(inputId);
    const charCount = charCountId ? document.getElementById(charCountId) : null;
    if (!form || !input) return;

    const autoResize = () => {
        input.style.height = 'auto';
        input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
        if (charCount) charCount.textContent = `${input.value.length}/4000`;
    };

    input.addEventListener('input', autoResize);
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            form.requestSubmit();
        }
    });

    form.addEventListener('submit', (e) => {
        e.preventDefault();
        const text = input.value.trim();
        if (!text || chatState.isSending) return;
        input.value = '';
        autoResize();
        sendChatMessage(text);
    });
}

function initChatbotUI() {
    bindChatComposer('chatForm', 'chatInput', 'chatCharCount');
    bindChatComposer('drawerChatForm', 'drawerChatInput', null);

    const modelSelect = document.getElementById('chatModelSelect');
    if (modelSelect) {
        modelSelect.addEventListener('change', (e) => {
            chatState.selectedModel = e.target.value;
            updateActiveModelLabels(chatState.selectedModel);
        });
    }

    const sessionKeyInput = document.getElementById('sessionApiKeyInput');
    if (sessionKeyInput) {
        sessionKeyInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                applySessionApiKey();
            }
        });
    }

    const loginForm = document.getElementById('loginForm');
    if (loginForm) loginForm.addEventListener('submit', handleLoginSubmit);

    const registerForm = document.getElementById('registerForm');
    if (registerForm) registerForm.addEventListener('submit', handleRegisterSubmit);

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && chatState.drawerOpen) {
            toggleChatDrawer(false);
        }
    });

    renderChatMessages();
    fetchChatStatus();
}

// ================= BOOTSTRAP =================
window.addEventListener('DOMContentLoaded', () => {
    initChatbotUI();
    loadPreset('borderline');

    runPageLoader(() => {
        checkAuthSession(true);
    });
});
