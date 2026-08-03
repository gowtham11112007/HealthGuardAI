/* ============================================================
   HealthGuard AI — Premium JS
   Personalized Health Risk Forecasting Using Markov Chains
   ============================================================ */

"use strict";

/* ───────────────────────────── CHART THEME  (Purple) ───────────────────────────── */
const CHART_COLORS = {
    excellent: "#22c55e",
    good:      "#818cf8",
    fair:      "#f59e0b",
    attention: "#ef4444",
    primary:   "#a855f7",
    cyan:      "#c084fc",
    pink:      "#ec4899"
};
const chartColors = [CHART_COLORS.excellent, CHART_COLORS.good, CHART_COLORS.fair, CHART_COLORS.attention];
const stateLabels = ["Excellent", "Good", "Fair", "Needs Attention"];

const CHART_DEFAULTS = {
    responsive: true,
    maintainAspectRatio: true,
    animation: { duration: 1100, easing: "easeOutQuart" },
    plugins: {
        legend: {
            position: "bottom",
            labels: {
                color: "#a0a0c0",
                font: { family: "'Plus Jakarta Sans', 'Inter', sans-serif", size: 12, weight: "600" },
                padding: 18,
                usePointStyle: true,
                pointStyleWidth: 10,
                boxHeight: 8
            }
        },
        tooltip: {
            backgroundColor: "rgba(12, 4, 32, 0.94)",
            borderColor: "rgba(168, 85, 247, 0.3)",
            borderWidth: 1,
            titleColor: "#f0e8ff",
            bodyColor: "#a0a0c0",
            padding: 14,
            cornerRadius: 12,
            titleFont: { family: "'Plus Jakarta Sans', sans-serif", size: 13, weight: "700" },
            bodyFont: { family: "'Plus Jakarta Sans', sans-serif", size: 12 },
            callbacks: {}
        }
    }
};

const CHART_SCALE_DEFAULTS = {
    grid: { color: "rgba(168, 85, 247, 0.07)", drawBorder: false },
    border: { color: "transparent" },
    ticks: {
        color: "#7a6a9a",
        font: { family: "'Plus Jakarta Sans', sans-serif", size: 11, weight: "600" }
    }
};

/* ───────────────────────────── HELPERS ───────────────────────────── */
function parseDataset(element, key) {
    if (!element || !element.dataset[key]) return null;
    try {
        return JSON.parse(element.dataset[key]);
    } catch (err) {
        console.error(`Invalid chart data for "${key}"`, err);
        return null;
    }
}

function canRenderChart(canvas) {
    return canvas && typeof Chart !== "undefined";
}

/* ───────────────────────────── CHART BUILDERS ───────────────────────────── */
function buildPieChart() {
    const canvas = document.getElementById("currentPieChart");
    const data = parseDataset(canvas, "current");
    if (!canRenderChart(canvas) || !data) return;

    new Chart(canvas, {
        type: "doughnut",
        data: {
            labels: Object.keys(data),
            datasets: [{
                data: Object.values(data),
                backgroundColor: chartColors.map(c => c + "cc"),
                borderColor: chartColors,
                borderWidth: 2,
                hoverBorderWidth: 3,
                hoverOffset: 8
            }]
        },
        options: {
            ...CHART_DEFAULTS,
            cutout: "62%",
            plugins: {
                ...CHART_DEFAULTS.plugins,
                legend: { ...CHART_DEFAULTS.plugins.legend, position: "bottom" }
            }
        }
    });
}

function buildProgressionChart() {
    const canvas = document.getElementById("progressionLineChart");
    const forecasts = parseDataset(canvas, "forecasts");
    if (!canRenderChart(canvas) || !forecasts) return;

    const months = Object.keys(forecasts);
    const stateColors = {
        "Excellent":       { line: "#22c55e", fill: "rgba(34,197,94,0.08)"  },
        "Good":            { line: "#818cf8", fill: "rgba(129,140,248,0.10)" },
        "Fair":            { line: "#f59e0b", fill: "rgba(245,158,11,0.08)"  },
        "Needs Attention": { line: "#ef4444", fill: "rgba(239,68,68,0.08)"   }
    };

    const datasets = stateLabels.map(state => ({
        label: state,
        data: months.map(m => parseFloat((forecasts[m][state] || 0).toFixed(1))),
        borderColor: stateColors[state].line,
        backgroundColor: stateColors[state].fill,
        borderWidth: 2.5,
        pointRadius: 5,
        pointHoverRadius: 8,
        pointBackgroundColor: stateColors[state].line,
        pointBorderColor: "rgba(8,2,26,0.85)",
        pointBorderWidth: 2,
        fill: true,
        tension: 0.45
    }));

    new Chart(canvas, {
        type: "line",
        data: { labels: months.map(m => `${m} mo`), datasets },
        options: {
            ...CHART_DEFAULTS,
            interaction: { mode: "index", intersect: false },
            plugins: {
                ...CHART_DEFAULTS.plugins,
                tooltip: {
                    ...CHART_DEFAULTS.plugins.tooltip,
                    callbacks: {
                        label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}%`
                    }
                }
            },
            scales: {
                x: { ...CHART_SCALE_DEFAULTS },
                y: {
                    ...CHART_SCALE_DEFAULTS,
                    beginAtZero: true,
                    suggestedMax: 100,
                    ticks: { ...CHART_SCALE_DEFAULTS.ticks, callback: v => `${v}%` }
                }
            }
        }
    });
}

function buildFutureBarChart() {
    const canvas = document.getElementById("futureBarChart");
    const data = parseDataset(canvas, "future");
    if (!canRenderChart(canvas) || !data) return;

    new Chart(canvas, {
        type: "bar",
        data: {
            labels: Object.keys(data),
            datasets: [{
                label: "Probability (%)",
                data: Object.values(data),
                backgroundColor: chartColors.map(c => c + "aa"),
                borderColor: chartColors,
                borderWidth: 2,
                borderRadius: 8,
                borderSkipped: false,
                hoverBackgroundColor: chartColors
            }]
        },
        options: {
            ...CHART_DEFAULTS,
            scales: {
                x: { ...CHART_SCALE_DEFAULTS },
                y: {
                    ...CHART_SCALE_DEFAULTS,
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        ...CHART_SCALE_DEFAULTS.ticks,
                        callback: v => `${v}%`
                    }
                }
            },
            plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } }
        }
    });
}

function buildStateCountChart() {
    const canvas = document.getElementById("stateCountChart");
    const counts = parseDataset(canvas, "counts");
    if (!canRenderChart(canvas) || !counts) return;

    new Chart(canvas, {
        type: "doughnut",
        data: {
            labels: Object.keys(counts),
            datasets: [{
                data: Object.values(counts),
                backgroundColor: chartColors.map(c => c + "c0"),
                borderColor: "rgba(8,2,26,0.6)",
                borderWidth: 3,
                hoverOffset: 14,
                hoverBorderWidth: 0
            }]
        },
        options: {
            ...CHART_DEFAULTS,
            cutout: "65%",
            plugins: {
                ...CHART_DEFAULTS.plugins,
                tooltip: {
                    ...CHART_DEFAULTS.plugins.tooltip,
                    callbacks: { label: ctx => ` ${ctx.label}: ${ctx.parsed}` }
                }
            }
        }
    });
}

function buildVitalsTrendChart() {
    const canvas = document.getElementById("vitalsTrendChart");
    const trend = parseDataset(canvas, "trend");
    if (!canRenderChart(canvas) || !trend || !trend.labels || !trend.labels.length) return;

    const n = trend.labels.length;
    // Show at least a point even with 1 record
    const ptRadius = n === 1 ? 6 : (n <= 3 ? 5 : 4);
    const ptHover  = ptRadius + 3;

    const mkDataset = (label, data, color, axisID, fill = false, dash = []) => ({
        label,
        data,
        borderColor: color,
        backgroundColor: fill ? color + "18" : "transparent",
        fill,
        borderWidth: 2.2,
        borderDash: dash,
        pointRadius: ptRadius,
        pointHoverRadius: ptHover,
        pointBackgroundColor: color,
        pointBorderColor: "rgba(8,2,26,0.9)",
        pointBorderWidth: 1.5,
        tension: n === 1 ? 0 : 0.4,
        yAxisID: axisID
    });

    new Chart(canvas, {
        type: "line",
        data: {
            labels: trend.labels,
            datasets: [
                mkDataset("Health Score",  trend.health_score, "#a855f7", "score",  true),
                mkDataset("Systolic BP",   trend.systolic,     "#ef4444", "vitals", false),
                mkDataset("Diastolic BP",  trend.diastolic,    "#f97316", "vitals", false, [4,3]),
                mkDataset("Blood Sugar",   trend.blood_sugar,  "#f59e0b", "sugar",  false),
                mkDataset("BMI",           trend.bmi,          "#22c55e", "bmi",    false, [2,2])
            ]
        },
        options: {
            ...CHART_DEFAULTS,
            interaction: { mode: "index", intersect: false },
            scales: {
                x: {
                    ...CHART_SCALE_DEFAULTS,
                    ticks: {
                        ...CHART_SCALE_DEFAULTS.ticks,
                        maxRotation: 45,
                        callback: (_, i) => {
                            const lbl = trend.labels[i] || "";
                            return lbl.length > 5 ? lbl.slice(5) : lbl; // show MM-DD
                        }
                    }
                },
                score: {
                    ...CHART_SCALE_DEFAULTS,
                    position: "left",
                    min: 0, max: 100,
                    title: { display: true, text: "Score (0–100)", color: "#a855f7", font: { size: 10, weight: "700" } },
                    ticks: { ...CHART_SCALE_DEFAULTS.ticks, callback: v => v }
                },
                vitals: {
                    ...CHART_SCALE_DEFAULTS,
                    position: "right",
                    beginAtZero: false,
                    title: { display: true, text: "BP (mmHg)", color: "#ef4444", font: { size: 10, weight: "700" } },
                    grid: { drawOnChartArea: false },
                    ticks: { ...CHART_SCALE_DEFAULTS.ticks, callback: v => v }
                },
                sugar: {
                    display: false,
                    beginAtZero: false
                },
                bmi: {
                    display: false,
                    beginAtZero: false
                }
            }
        }
    });
}

/* ───────────────────────────── PARTICLE CANVAS ───────────────────────────── */
function setupParticleCanvas() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (window.matchMedia("(max-width: 760px)").matches) return;

    const existing = document.getElementById("particleCanvas");
    if (existing) existing.remove();

    const canvas = document.createElement("canvas");
    canvas.id = "particleCanvas";
    canvas.setAttribute("aria-hidden", "true");
    document.body.prepend(canvas);

    const ctx = canvas.getContext("2d");
    const PARTICLE_COUNT = 55;
    const MAX_DIST = 130;
    const COLORS = ["#a855f7", "#818cf8", "#c084fc", "#ec4899", "#7c3aed"];

    let W, H, particles;

    function resize() {
        W = canvas.width  = window.innerWidth;
        H = canvas.height = window.innerHeight;
    }

    function mkParticle() {
        return {
            x:  Math.random() * W,
            y:  Math.random() * H,
            vx: (Math.random() - 0.5) * 0.45,
            vy: (Math.random() - 0.5) * 0.45,
            r:  Math.random() * 1.8 + 0.6,
            color: COLORS[Math.floor(Math.random() * COLORS.length)],
            alpha: Math.random() * 0.45 + 0.15
        };
    }

    function init() {
        resize();
        particles = Array.from({ length: PARTICLE_COUNT }, mkParticle);
    }

    let animId;
    function tick() {
        ctx.clearRect(0, 0, W, H);

        for (let i = 0; i < particles.length; i++) {
            const p = particles[i];
            p.x += p.vx;
            p.y += p.vy;

            if (p.x < -10) p.x = W + 10;
            if (p.x > W + 10) p.x = -10;
            if (p.y < -10) p.y = H + 10;
            if (p.y > H + 10) p.y = -10;

            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = p.color;
            ctx.globalAlpha = p.alpha;
            ctx.fill();

            for (let j = i + 1; j < particles.length; j++) {
                const q = particles[j];
                const dx = p.x - q.x;
                const dy = p.y - q.y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < MAX_DIST) {
                    const lineAlpha = (1 - dist / MAX_DIST) * 0.15;
                    ctx.beginPath();
                    ctx.moveTo(p.x, p.y);
                    ctx.lineTo(q.x, q.y);
                    ctx.strokeStyle = "#a855f7";
                    ctx.globalAlpha = lineAlpha;
                    ctx.lineWidth = 0.7;
                    ctx.stroke();
                }
            }
        }

        ctx.globalAlpha = 1;
        animId = requestAnimationFrame(tick);
    }

    init();
    tick();
    window.addEventListener("resize", () => { resize(); });

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            cancelAnimationFrame(animId);
        } else {
            animId = requestAnimationFrame(tick);
        }
    });
}

/* ───────────────────────────── CURSOR GLOW ───────────────────────────── */
function setupCursorGlow() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (window.matchMedia("(max-width: 760px), (pointer: coarse)").matches) return;

    const glow = document.createElement("div");
    glow.className = "cursor-glow";
    glow.setAttribute("aria-hidden", "true");
    document.body.appendChild(glow);

    let mx = 0, my = 0;

    document.addEventListener("mousemove", e => {
        mx = e.clientX;
        my = e.clientY;
        glow.style.left = mx + "px";
        glow.style.top  = my + "px";
    });
}

/* ───────────────────────────── LOADING OVERLAY ───────────────────────────── */
function setupLoadingOverlay() {
    const overlay = document.createElement("div");
    overlay.className = "loading-overlay";
    overlay.setAttribute("aria-hidden", "true");
    overlay.innerHTML = `
        <div class="loading-spinner">
            <div class="loading-pulse-ring"></div>
        </div>
        <span class="loading-text">Analysing your health data…</span>
    `;
    document.body.appendChild(overlay);

    const forms = document.querySelectorAll("form[method='post']");
    forms.forEach(form => {
        const submit = form.querySelector('button[type="submit"], input[type="submit"], .forecast-submit');
        if (!submit) return;

        form.addEventListener("submit", () => {
            if (form.checkValidity && !form.checkValidity()) return;
            overlay.classList.add("active");
        });
    });
}

/* ───────────────────────────── BMI PREVIEW ───────────────────────────── */
function setupBmiPreview() {
    const heightInput = document.getElementById("heightInput");
    const weightInput = document.getElementById("weightInput");
    const bmiPreview  = document.getElementById("bmiPreview");
    if (!heightInput || !weightInput || !bmiPreview) return;

    function updateBmi() {
        const h = Number(heightInput.value);
        const w = Number(weightInput.value);
        if (!h || !w) { bmiPreview.textContent = "--"; return; }
        const hm = h / 100;
        bmiPreview.textContent = (w / (hm * hm)).toFixed(2);
    }

    heightInput.addEventListener("input", updateBmi);
    weightInput.addEventListener("input", updateBmi);
}

/* ───────────────────────────── LIVE WELLNESS PREVIEW ───────────────────────────── */
function setupLiveWellnessPreview() {
    const form      = document.querySelector(".assessment-form");
    const label     = document.getElementById("liveWellnessLabel");
    const meter     = document.getElementById("liveWellnessMeter");
    const sleepTime = document.querySelector('[name="sleep_time"]');
    const sleepHour = document.querySelector('[name="sleep_time_hour"]');
    if (!form || !label || !meter) return;

    function numberField(name, fallback = 0) {
        const f = form.querySelector(`[name="${name}"]`);
        const v = Number(f && f.value);
        return Number.isFinite(v) ? v : fallback;
    }

    function selectField(name) {
        const f = form.querySelector(`[name="${name}"]`);
        return f ? f.value.toLowerCase() : "";
    }

    function updateSleepHour() {
        if (!sleepTime || !sleepHour || !sleepTime.value) return;
        const [hours, minutes] = sleepTime.value.split(":").map(Number);
        if (Number.isFinite(hours) && Number.isFinite(minutes)) {
            sleepHour.value = (hours + minutes / 60).toFixed(1);
        }
    }

    function updatePreview() {
        const sleep     = numberField("sleep_hours");
        const exercise  = numberField("exercise_frequency");
        const water     = numberField("water_intake");
        const meals     = numberField("meals_per_day");
        const junk      = selectField("junk_food_frequency");
        const fruitVeg  = selectField("fruit_veg_intake");
        const breakfast = selectField("breakfast_regularity");
        const bmiText   = document.getElementById("bmiPreview")?.textContent || "";
        const bmi       = Number(bmiText);

        let score = 50;
        if (Number.isFinite(bmi)) score += bmi >= 18.5 && bmi < 25 ? 12 : -8;
        score += sleep >= 7 && sleep <= 9 ? 14 : sleep >= 6 ? 6 : sleep > 0 ? -10 : 0;
        score += Math.min(exercise, 7) * 3;
        score += water >= 2 ? 10 : water >= 1.5 ? 5 : water > 0 ? -8 : 0;
        score += meals >= 2 && meals <= 4 ? 6 : meals ? -5 : 0;
        score += breakfast === "regular" ? 6 : breakfast === "rarely" || breakfast === "never" ? -8 : 0;
        score += junk === "rarely" ? 8 : junk === "often" ? -8 : junk === "daily" ? -14 : 0;
        score += fruitVeg === "high" ? 8 : fruitVeg === "low" ? -7 : 0;

        score = Math.max(0, Math.min(100, Math.round(score)));
        const state = score >= 82 ? "Excellent" : score >= 65 ? "Good" : score >= 45 ? "Fair" : "Needs Attention";
        label.textContent = `${state} preview (${score}/100)`;
        meter.style.width = `${score}%`;
        meter.dataset.state = state.toLowerCase().replace(/\s+/g, "-");
    }

    if (sleepTime) {
        sleepTime.addEventListener("input", () => { updateSleepHour(); updatePreview(); });
    }
    form.addEventListener("input",  updatePreview);
    form.addEventListener("change", updatePreview);
    updatePreview();
}

/* ───────────────────────────── PERSON SELECTOR ───────────────────────────── */
function setupPersonSelector() {
    const personSelect  = document.getElementById("personSelect");
    const nameInput     = document.getElementById("personNameInput");
    const contactInput  = document.getElementById("contactInput");
    if (!personSelect || !nameInput || !contactInput) return;

    const reusableFields = {
        age: "age", gender: "gender", heightCm: "height_cm",
        occupation: "occupation", emergencyContact: "emergency_contact",
        dietPreference: "diet_preference", smokingStatus: "smoking_status",
        alcoholStatus: "alcohol_status", exerciseFrequency: "exercise_frequency",
        diabetesHistory: "diabetes_history", bpHistory: "bp_history",
        heartDiseaseHistory: "heart_disease_history", cholesterolHistory: "cholesterol_history",
        familyHistory: "family_history", mealsPerDay: "meals_per_day",
        breakfastRegularity: "breakfast_regularity", junkFoodFrequency: "junk_food_frequency",
        fruitVegIntake: "fruit_veg_intake", proteinIntake: "protein_intake"
    };

    function setNamedField(name, value) {
        const field = document.querySelector(`[name="${name}"]`);
        if (!field || !value) return;
        field.value = value;
        field.dispatchEvent(new Event("input",  { bubbles: true }));
        field.dispatchEvent(new Event("change", { bubbles: true }));
    }

    personSelect.addEventListener("change", () => {
        const option = personSelect.selectedOptions[0];
        if (!option || !personSelect.value) {
            nameInput.value = "";
            contactInput.value = "";
            return;
        }
        nameInput.value    = option.dataset.name    || "";
        contactInput.value = option.dataset.contact || "";
        Object.entries(reusableFields).forEach(([dk, fn]) => {
            setNamedField(fn, option.dataset[dk] || "");
        });
    });
}

/* ───────────────────────────── ASSISTANT CHAT ───────────────────────────── */
function setupAssistantChat() {
    const form     = document.getElementById("assistantForm");
    const input    = document.getElementById("assistantQuestion");
    const messages = document.getElementById("assistantMessages");
    if (!form || !input || !messages) return;

    function appendMessage(role, text, context = "") {
        const msg = document.createElement("div");
        msg.className = `assistant-message ${role}`;
        const strong = document.createElement("strong");
        strong.textContent = role === "user" ? "You" : "HealthGuard AI";
        const p = document.createElement("p");
        p.textContent = text;
        msg.append(strong, p);
        if (context) {
            const small = document.createElement("small");
            small.textContent = context;
            msg.appendChild(small);
        }
        messages.appendChild(msg);
        messages.scrollTop = messages.scrollHeight;
    }

    async function askAssistant(question) {
        appendMessage("user", question);
        input.value    = "";
        input.disabled = true;
        const typingMsg = document.createElement("div");
        typingMsg.className = "assistant-message ai";
        typingMsg.innerHTML = "<strong>HealthGuard AI</strong><p style='color:var(--muted);font-style:italic'>Analysing…</p>";
        messages.appendChild(typingMsg);
        messages.scrollTop = messages.scrollHeight;

        try {
            const res = await fetch("/api/assistant", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ question, person_id: form.dataset.personId || "" })
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            typingMsg.remove();
            appendMessage(data.urgency === "urgent" ? "urgent" : "ai", data.answer, data.context);
        } catch {
            typingMsg.remove();
            appendMessage("urgent", "I could not reach the assistant service. Please try again.");
        } finally {
            input.disabled = false;
            input.focus();
        }
    }

    form.addEventListener("submit", e => {
        e.preventDefault();
        const q = input.value.trim();
        if (q) askAssistant(q);
    });

    document.querySelectorAll("[data-prompt]").forEach(btn => {
        btn.addEventListener("click", () => askAssistant(btn.dataset.prompt));
    });
}

/* ───────────────────────────── HISTORY DELETION ───────────────────────────── */
function setupHistoryDeletion() {
    const form = document.getElementById("deleteHistoryForm");
    if (!form) return;

    const selectVisibleBtn = document.getElementById("selectVisibleRecords");
    const checkboxes = Array.from(form.querySelectorAll(".record-checkbox"));

    if (selectVisibleBtn) {
        selectVisibleBtn.addEventListener("click", () => {
            const shouldSelect = checkboxes.some(cb => !cb.checked);
            checkboxes.forEach(cb => { cb.checked = shouldSelect; });
            selectVisibleBtn.textContent = shouldSelect ? "Clear Selection" : "Select Visible";
        });
    }

    form.addEventListener("submit", e => {
        const selectedCount = checkboxes.filter(cb => cb.checked).length;
        if (!selectedCount) {
            e.preventDefault();
            alert("Select at least one assessment record to delete.");
            return;
        }
        const confirmed = confirm(`Delete ${selectedCount} selected assessment record${selectedCount === 1 ? "" : "s"}? This cannot be undone.`);
        if (!confirmed) e.preventDefault();
    });
}

/* ───────────────────────────── DARK MODE ───────────────────────────── */
function setupDarkMode() {
    const toggle = document.getElementById("darkModeToggle");
    if (!toggle) return;
    toggle.addEventListener("change", () => {
        document.body.classList.toggle("dark-mode", toggle.checked);
    });
}

/* ───────────────────────────── CLICK RIPPLE ───────────────────────────── */
function setupClickRipple() {
    document.addEventListener("click", e => {
        const target = e.target.closest("a, button");
        if (!target) return;
        if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

        const ripple = document.createElement("span");
        ripple.className = "click-ripple";
        const rect = target.getBoundingClientRect();
        ripple.style.left = `${e.clientX - rect.left}px`;
        ripple.style.top  = `${e.clientY - rect.top}px`;
        target.appendChild(ripple);
        ripple.addEventListener("animationend", () => ripple.remove(), { once: true });
    });
}

/* ───────────────────────────── SCROLL REVEAL ───────────────────────────── */
function setupScrollReveal() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const revealable = Array.from(
        document.querySelectorAll(".panel, .stat-card, .feature-panel, .scenario-card, .assistant-message")
    );
    revealable.forEach(el => el.classList.add("panel-reveal"));

    const observer = new IntersectionObserver(
        entries => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("revealed");
                    observer.unobserve(entry.target);
                }
            });
        },
        { threshold: 0.07, rootMargin: "0px 0px -24px 0px" }
    );

    revealable.forEach(el => observer.observe(el));
}

/* ───────────────────────────── ANIMATED COUNTERS ───────────────────────────── */
function animateCounters() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const statValues = Array.from(document.querySelectorAll(".stat-card strong"));
    statValues.forEach((el, index) => {
        const rawText = el.textContent.trim();
        const numeric = parseFloat(rawText.replace(/[^0-9.]/g, ""));
        if (!Number.isFinite(numeric) || rawText === "--" || rawText === "") return;

        const suffix   = rawText.replace(/[0-9.]/g, "");
        const duration = 1100;
        const start    = performance.now();
        const decimals = rawText.includes(".") ? 1 : 0;

        el.style.animationDelay = `${index * 90}ms`;

        function tick(now) {
            const elapsed  = now - start;
            const progress = Math.min(elapsed / duration, 1);
            const eased    = 1 - Math.pow(1 - progress, 3);
            el.textContent = (numeric * eased).toFixed(decimals) + suffix;
            if (progress < 1) {
                requestAnimationFrame(tick);
            } else {
                el.textContent = rawText;
            }
        }
        requestAnimationFrame(tick);
    });
}

/* ───────────────────────────── SCENARIO CARDS ───────────────────────────── */
function setupScenarioCards() {
    const cards   = Array.from(document.querySelectorAll("[data-scenario-period]"));
    const details = Array.from(document.querySelectorAll("[data-scenario-detail]"));
    if (!cards.length || !details.length) return;

    cards[0].classList.add("active");
    cards.forEach(card => {
        card.addEventListener("click", () => {
            const period = card.dataset.scenarioPeriod;
            cards.forEach(c => c.classList.toggle("active", c === card));
            details.forEach(d => {
                d.classList.toggle("hidden", d.dataset.scenarioDetail !== period);
            });
        });
    });
}

/* ───────────────────────────── SCENARIO METRIC HIGHLIGHTS ───────────────────────────── */
function enhanceScenarioDetails() {
    document.querySelectorAll(".scenario-detail").forEach(detail => {
        Array.from(detail.querySelectorAll(".metric-value")).forEach(metric => {
            const value = Number(metric.textContent.replace("%", ""));
            if (!Number.isFinite(value)) return;
            metric.style.setProperty("--metric", `${value}%`);
            metric.closest("div")?.classList.add("metric-highlight");
        });
    });
}

/* ───────────────────────────── MEDICAL WALLPAPER (legacy fallback) ───────────────────────────── */
function setupMedicalWallpaper() {
    /* Particle canvas replaces this — only add CSS shapes if canvas failed */
    if (document.getElementById("particleCanvas")) return;
    if (window.matchMedia("(max-width: 760px), (prefers-reduced-motion: reduce)").matches) return;
    if (document.querySelector(".medical-wallpaper")) return;

    const wallpaper = document.createElement("div");
    wallpaper.className = "medical-wallpaper";
    wallpaper.setAttribute("aria-hidden", "true");

    const objects = [
        ["medical-object cross",        8, 18, 0],
        ["medical-object pulse",        18, 76, 3],
        ["medical-object capsule",      34, 12, 6],
        ["medical-object heart",        52, 82, 2],
        ["medical-object cross small",  70, 20, 8],
        ["medical-object capsule small",84, 68, 5],
        ["medical-object pulse wide",   92, 34, 10]
    ];

    objects.forEach(([className, left, top, delay]) => {
        const item = document.createElement("span");
        item.className = className;
        item.style.left          = `${left}%`;
        item.style.top           = `${top}%`;
        item.style.animationDelay = `${delay}s`;
        wallpaper.appendChild(item);
    });

    document.body.prepend(wallpaper);
}

/* ───────────────────────────── PAGE MOTION / TRANSITIONS ───────────────────────────── */
function setupPageMotion() {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!reduceMotion) {
        document.body.classList.add("page-ready");
    }

    document.addEventListener("click", e => {
        const link = e.target.closest("a[href]");
        if (!link) return;

        const href       = link.getAttribute("href") || "";
        const target     = link.getAttribute("target");
        const isExternal = /^https?:\/\//.test(href) || href.startsWith("tel:") || href.startsWith("mailto:");
        const isSamePage = href.startsWith("#");
        const hasModifier = e.metaKey || e.ctrlKey || e.shiftKey || e.altKey;

        if (target || isExternal || isSamePage || hasModifier) return;

        e.preventDefault();
        if (reduceMotion) {
            window.location.href = href;
            return;
        }

        document.body.classList.add("is-transitioning");
        document.body.classList.remove("page-ready");
        document.body.classList.add("page-leaving");

        window.setTimeout(() => { window.location.href = href; }, 260);
    });

    window.addEventListener("pageshow", () => {
        document.body.classList.remove("is-transitioning");
        document.body.classList.remove("page-leaving");
        if (!reduceMotion) {
            document.body.classList.add("page-ready");
        }
    });
}

/* ───────────────────────────── INIT ───────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
    setupParticleCanvas();
    setupCursorGlow();
    setupPageMotion();
    setupLoadingOverlay();
    setupClickRipple();
    setupScrollReveal();
    setupPersonSelector();
    setupAssistantChat();
    setupHistoryDeletion();
    setupBmiPreview();
    setupLiveWellnessPreview();
    setupDarkMode();
    setupScenarioCards();
    enhanceScenarioDetails();
    buildPieChart();
    buildProgressionChart();
    buildFutureBarChart();
    buildStateCountChart();
    buildVitalsTrendChart();
    animateCounters();
    setupMedicalWallpaper();
});
