const statusNode = document.getElementById('status');
const form = document.getElementById('upload-form');
const input = document.getElementById('image-input');
const resultCard = document.getElementById('result-card');
const predictionName = document.getElementById('prediction-name');
const predictionConfidence = document.getElementById('prediction-confidence');
const confidenceFill = document.getElementById('confidence-fill');
const historyList = document.getElementById('history-list');

async function showModelStatus() {
  try {
    const response = await fetch('/api/model');
    const model = await response.json();
    if (model.source === 'synthetic') {
      statusNode.textContent =
        'Demo model active. Retrain with the full dataset for reliable disease predictions.';
    }
  } catch {
    statusNode.textContent = 'Could not load model information.';
  }
}

async function refreshHistory() {
  const response = await fetch('/api/history');
  const data = await response.json();
  const entries = data.history || [];

  if (!entries.length) {
    historyList.innerHTML = '<li>No predictions yet.</li>';
    return;
  }

  historyList.innerHTML = entries
    .map((item) => {
      const prediction = item.prediction || {};
      const label = prediction.label || 'Unknown';
      const confidence = prediction.confidence || 0;
      return `
        <li>
          <strong>${label}</strong>
          <span>${confidence}% confidence</span>
        </li>
      `;
    })
    .join('');
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();

  const file = input.files[0];
  if (!file) {
    statusNode.textContent = 'Please select an image first.';
    return;
  }

  statusNode.textContent = 'Analyzing image...';
  const formData = new FormData();
  formData.append('image', file);

  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || 'Prediction failed.');
    }

    const result = payload.result;
    const confidenceValue = Number(result.confidence || 0);

    predictionName.textContent = result.label;
    predictionConfidence.textContent = `${confidenceValue}%`;
    confidenceFill.style.width = `${Math.max(5, confidenceValue)}%`;
    resultCard.classList.remove('hidden');
    statusNode.textContent = 'Prediction complete.';
    await refreshHistory();
  } catch (error) {
    statusNode.textContent = error.message;
    resultCard.classList.add('hidden');
  }
});

refreshHistory();
showModelStatus();
