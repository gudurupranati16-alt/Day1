// ── Live bar updates ─────────────────────────────────────
function liveValidate(input, min, max) {
  const val = parseFloat(input.value);
  const id  = input.id;

  const bar = document.getElementById("bar-" + id);
  if (bar) {
    const pct = isNaN(val) ? 0 : Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
    bar.style.width = pct + "%";
  }

  if (!isNaN(val) && val >= min && val <= max) {
    input.classList.remove("invalid");
  } else if (input.value !== "") {
    input.classList.add("invalid");
  }
}

// ── Main predict function ────────────────────────────────
function predict() {
  const errorBox = document.getElementById("error-msg");
  errorBox.style.display = "none";

  const fields = [
    { id: "attendance",  min: 0, max: 100 },
    { id: "assignment",  min: 0, max: 100 },
    { id: "internal",    min: 0, max: 100 },
    { id: "study",       min: 0, max: 10  },
  ];

  // Validate
  for (const f of fields) {
    const el  = document.getElementById(f.id);
    const val = parseFloat(el.value);
    if (isNaN(val) || val < f.min || val > f.max) {
      errorBox.textContent = `Please enter a valid value for ${f.id} (${f.min}–${f.max}).`;
      errorBox.style.display = "block";
      el.focus();
      return;
    }
  }

  const payload = {
    attendance: parseFloat(document.getElementById("attendance").value),
    assignment: parseFloat(document.getElementById("assignment").value),
    internal:   parseFloat(document.getElementById("internal").value),
    study:      parseFloat(document.getElementById("study").value),
  };

  const btn = document.querySelector(".btn-predict");
  btn.disabled = true;
  btn.querySelector(".btn-text").textContent = "Predicting…";

  fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })
  .then(res => res.json())
  .then(result => {
    btn.disabled = false;
    btn.querySelector(".btn-text").textContent = "Predict Performance";

    if (result.error) {
      errorBox.textContent = "Server error: " + result.error;
      errorBox.style.display = "block";
      return;
    }

    showResult(result);
    populateCalc(result);
  })
  .catch(err => {
    btn.disabled = false;
    btn.querySelector(".btn-text").textContent = "Predict Performance";
    errorBox.textContent = "Network error: " + err.message;
    errorBox.style.display = "block";
  });
}

// ── Render result card ───────────────────────────────────
function showResult(result) {
  const card  = document.getElementById("result-card");
  const score = result.score;
  const cat   = result.category.toLowerCase();

  card.style.display = "flex";

  // Animated score ring (circumference = 2π×50 ≈ 314)
  const circle = document.getElementById("ring-circle");
  const offset = 314 - (score / 100) * 314;
  circle.style.strokeDashoffset = offset;

  // Colour by category
  const colours = { poor: "#ef4444", average: "#f59e0b", excellent: "#22c55e" };
  circle.style.stroke = colours[cat] || "#4f9eff";

  document.getElementById("ring-score").textContent = score;

  const badge = document.getElementById("category-badge");
  badge.textContent = result.category;
  badge.className = "category-badge " + cat;

  const captions = {
    poor:      "Focus on improving attendance and study hours.",
    average:   "Good foundation — consistent effort will push you higher.",
    excellent: "Outstanding performance! Keep up the great work.",
  };
  document.getElementById("result-caption").textContent = captions[cat] || "";
}

// ── Populate Calculation tab ─────────────────────────────
function populateCalc(result) {
  const table     = document.getElementById("calc-table");
  const tbody     = document.getElementById("calc-body");
  const resBlock  = document.getElementById("calc-result-block");

  const labels = {
    attendance:  "Attendance (%)",
    assignment:  "Assignment Score",
    internal:    "Internal Marks",
    study_hours: "Study Hours / Day",
  };

  tbody.innerHTML = "";

  for (const key of ["attendance", "assignment", "internal", "study_hours"]) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${labels[key]}</td>
      <td>${result.inputs[key]}</td>
      <td>${result.normalized[key]}</td>
    `;
    tbody.appendChild(tr);
  }

  table.style.display = "table";

  document.getElementById("calc-nn-score").textContent = result.score;
  document.getElementById("calc-fuzzy").textContent    = result.category;
  resBlock.style.display = "block";

  // Remove the "run a prediction first" note
  document.querySelector(".calc-note").style.display = "none";
}

// ── Tab switching ────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));

  document.getElementById("tab-" + name).classList.add("active");
  event.currentTarget.classList.add("active");
}