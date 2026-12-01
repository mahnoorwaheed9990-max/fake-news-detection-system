const textArea = document.getElementById("newsText");
const analyzeBtn = document.getElementById("analyzeBtn");
const charCount = document.getElementById("charCount");

textArea.addEventListener("input", () => {
  charCount.textContent = `${textArea.value.length.toLocaleString()} characters`;
});

analyzeBtn.addEventListener("click", async () => {
  const text = textArea.value.trim();
  hideMessages();
  if (text.length < 30) {
    showError("Please enter at least 30 characters of news text.");
    return;
  }
  analyzeBtn.disabled = true;
  analyzeBtn.querySelector("span").textContent = "Analyzing...";
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Analysis failed.");
    showResult(data);
    await Promise.all([loadStats(), loadHistory()]);
  } catch (error) {
    showError(error.message);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.querySelector("span").textContent = "Analyze credibility";
  }
});

function hideMessages() {
  document.getElementById("errorMessage").classList.add("hidden");
}
function showError(message) {
  const error = document.getElementById("errorMessage");
  error.textContent = message;
  error.classList.remove("hidden");
}
function showResult(data) {
  const fake = data.prediction === "FAKE";
  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("resultState").classList.remove("hidden");
  const icon = document.getElementById("resultIcon");
  const label = document.getElementById("resultLabel");
  icon.textContent = fake ? "!" : "✓";
  icon.className = "result-icon " + (fake ? "fake" : "");
  label.textContent = fake ? "LIKELY FAKE NEWS" : "LIKELY REAL NEWS";
  label.className = "result-label " + (fake ? "fake" : "real");
  document.getElementById("resultDescription").textContent = fake
    ? "The model found patterns more associated with fake articles in its training data."
    : "The model found patterns more associated with real articles in its training data.";
  document.getElementById("confidenceValue").textContent = `${data.confidence}%`;
  document.getElementById("confidenceBar").style.width = `${data.confidence}%`;
  document.getElementById("resultNote").textContent = data.note;
}
async function loadStats() {
  const response = await fetch("/api/stats");
  const data = await response.json();
  document.getElementById("totalStat").textContent = data.total;
  document.getElementById("fakeStat").textContent = data.fake;
  document.getElementById("realStat").textContent = data.real;
}
async function loadHistory() {
  const response = await fetch("/api/history");
  const data = await response.json();
  const list = document.getElementById("historyList");
  if (!data.items.length) {
    list.innerHTML = '<div class="history-empty">No analyses yet. Your recent checks will appear here.</div>';
    return;
  }
  list.innerHTML = data.items.map(item => {
    const excerpt = escapeHtml(item.article.slice(0, 105)) + (item.article.length > 105 ? "…" : "");
    const fake = item.prediction === "FAKE";
    return `<div class="history-item">
      <div class="history-text" title="${escapeHtml(item.article)}">${excerpt}</div>
      <div class="history-meta"><span class="pill ${fake ? "fake" : ""}">${item.prediction}</span></div>
    </div>`;
  }).join("");
}
function escapeHtml(value) {
  return value.replace(/[&<>"']/g, char => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#039;"
  })[char]);
}
loadStats();
loadHistory();
