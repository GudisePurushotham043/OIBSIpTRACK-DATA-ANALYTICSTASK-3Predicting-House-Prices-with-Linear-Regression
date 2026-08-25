/**
 * ML Analytics Platform — Client-side Prediction Engine & Dashboard Logic
 */

// Tab Navigation
function switchTab(tabId) {
  // Update nav tabs
  document.querySelectorAll('.nav-tab').forEach(btn => {
    btn.classList.remove('active');
    btn.setAttribute('aria-selected', 'false');
  });
  const activeBtn = document.getElementById(`tab-btn-${tabId}`);
  if (activeBtn) {
    activeBtn.classList.add('active');
    activeBtn.setAttribute('aria-selected', 'true');
  }

  // Update view visibility
  document.querySelectorAll('.dashboard-view').forEach(view => {
    view.classList.remove('active');
  });
  const activeView = document.getElementById(`view-${tabId}`);
  if (activeView) {
    activeView.classList.add('active');
  }
}

// -------------------------------------------------------------
// Task 1: House Price Live Predictor Logic
// -------------------------------------------------------------
function calculateHousePrice() {
  const area = parseFloat(document.getElementById('house-area').value);
  const age = parseFloat(document.getElementById('house-age').value);
  const bedrooms = parseFloat(document.getElementById('house-beds').value);
  const bathrooms = parseFloat(document.getElementById('house-baths').value);
  const garage = parseFloat(document.getElementById('house-garage').value);
  const quality = parseFloat(document.getElementById('house-quality').value);
  const neighborhood = document.getElementById('house-neighborhood').value;
  const hasPool = document.getElementById('house-pool').value;

  // Update slider display labels
  document.getElementById('val-area').textContent = `${area.toLocaleString()} sq.ft`;
  document.getElementById('val-age').textContent = `${age} yrs`;

  // Base learned regression coefficients
  let basePrice = 50000;
  let price = (
    basePrice
    + (area * 115.0)
    + (bedrooms * 8500.0)
    + (bathrooms * 14000.0)
    - (age * 650.0)
    + (garage * 12500.0)
    + (quality * 18000.0)
  );

  // Neighborhood adjustments
  if (neighborhood === 'Downtown') price += 45000;
  else if (neighborhood === 'Suburban') price += 20000;
  else if (neighborhood === 'Urban') price += 10000;

  // Pool adjustment
  if (hasPool === 'Yes') price += 22000;

  // Bounds
  price = Math.max(75000, Math.min(950000, price));
  const roundedPrice = Math.round(price / 100) * 100;

  // Animate price display
  const priceDisplay = document.getElementById('predicted-price-val');
  priceDisplay.textContent = roundedPrice.toLocaleString();

  // 95% CI (+/- 1.96 * RMSE = ~36,600)
  const rmse = 18713;
  const lowerCI = Math.max(50000, Math.round(roundedPrice - (1.96 * rmse)));
  const upperCI = Math.round(roundedPrice + (1.96 * rmse));
  document.getElementById('price-ci').textContent = `$${lowerCI.toLocaleString()} – $${upperCI.toLocaleString()}`;
}

function resetHouseForm() {
  document.getElementById('house-area').value = 2450;
  document.getElementById('house-age').value = 8;
  document.getElementById('house-beds').value = '3';
  document.getElementById('house-baths').value = '2.0';
  document.getElementById('house-garage').value = '2';
  document.getElementById('house-quality').value = '7';
  document.getElementById('house-neighborhood').value = 'Downtown';
  document.getElementById('house-pool').value = 'No';
  calculateHousePrice();
}

// -------------------------------------------------------------
// Task 2: Wine Quality Live Classifier Logic
// -------------------------------------------------------------
function calculateWineQuality() {
  const alcohol = parseFloat(document.getElementById('wine-alcohol').value);
  const volatileAcidity = parseFloat(document.getElementById('wine-volatile-acidity').value);
  const sulphates = parseFloat(document.getElementById('wine-sulphates').value);
  const citricAcid = parseFloat(document.getElementById('wine-citric-acid').value);
  const ph = parseFloat(document.getElementById('wine-ph').value);
  const sugar = parseFloat(document.getElementById('wine-sugar').value);
  const chlorides = parseFloat(document.getElementById('wine-chlorides').value);
  const totalSo2 = parseFloat(document.getElementById('wine-total-so2').value);

  // Update slider display labels
  document.getElementById('val-alcohol').textContent = `${alcohol.toFixed(1)} %`;
  document.getElementById('val-volatile-acidity').textContent = `${volatileAcidity.toFixed(2)} g/dm³`;
  document.getElementById('val-sulphates').textContent = sulphates.toFixed(2);
  document.getElementById('val-citric-acid').textContent = citricAcid.toFixed(2);
  document.getElementById('val-ph').textContent = ph.toFixed(2);
  document.getElementById('val-sugar').textContent = `${sugar.toFixed(1)} g/L`;
  document.getElementById('val-chlorides').textContent = chlorides.toFixed(3);
  document.getElementById('val-total-so2').textContent = totalSo2.toFixed(0);

  // Standardized latent score simulation matching trained model
  const zAlcohol = (alcohol - 10.4) / 1.06;
  const zSulphates = (sulphates - 0.65) / 0.17;
  const zVolatile = (volatileAcidity - 0.53) / 0.18;
  const zCitric = (citricAcid - 0.27) / 0.19;
  const zChlorides = (chlorides - 0.087) / 0.047;

  const score = (
    0.42 * zAlcohol
    + 0.28 * zSulphates
    - 0.40 * zVolatile
    + 0.18 * zCitric
    - 0.12 * zChlorides
  );

  // Multiclass Softmax Logits Approximation
  let logitLow = -1.2 * score;
  let logitMed = 0.5 - 0.8 * Math.abs(score);
  let logitHigh = 1.3 * score;

  const expLow = Math.exp(logitLow);
  const expMed = Math.exp(logitMed);
  const expHigh = Math.exp(logitHigh);
  const sumExp = expLow + expMed + expHigh;

  const pLow = Math.round((expLow / sumExp) * 100);
  const pMed = Math.round((expMed / sumExp) * 100);
  const pHigh = 100 - pLow - pMed;

  // Update Probability Bars
  document.getElementById('prob-high').style.width = `${pHigh}%`;
  document.getElementById('pct-high').textContent = `${pHigh}%`;
  document.getElementById('prob-med').style.width = `${pMed}%`;
  document.getElementById('pct-med').textContent = `${pMed}%`;
  document.getElementById('prob-low').style.width = `${pLow}%`;
  document.getElementById('pct-low').textContent = `${pLow}%`;

  // Update Tier Badge
  const tierName = document.getElementById('tier-name');
  const tierIcon = document.getElementById('tier-icon');
  const tierBadge = document.getElementById('tier-badge-result');

  if (pHigh >= pMed && pHigh >= pLow) {
    tierName.textContent = 'High Quality Wine (Tier: High)';
    tierName.style.color = '#f472b6';
    tierIcon.textContent = '🌟';
    tierBadge.style.borderColor = 'rgba(236, 72, 153, 0.4)';
    tierBadge.style.background = 'rgba(236, 72, 153, 0.18)';
  } else if (pMed >= pLow) {
    tierName.textContent = 'Medium Quality Wine (Tier: Medium)';
    tierName.style.color = '#c084fc';
    tierIcon.textContent = '🍷';
    tierBadge.style.borderColor = 'rgba(168, 85, 247, 0.4)';
    tierBadge.style.background = 'rgba(168, 85, 247, 0.18)';
  } else {
    tierName.textContent = 'Low / Table Wine (Tier: Low)';
    tierName.style.color = '#94a3b8';
    tierIcon.textContent = '📉';
    tierBadge.style.borderColor = 'rgba(148, 163, 184, 0.4)';
    tierBadge.style.background = 'rgba(148, 163, 184, 0.18)';
  }
}

function resetWineForm() {
  document.getElementById('wine-alcohol').value = 11.8;
  document.getElementById('wine-volatile-acidity').value = 0.38;
  document.getElementById('wine-sulphates').value = 0.78;
  document.getElementById('wine-citric-acid').value = 0.42;
  document.getElementById('wine-ph').value = 3.28;
  document.getElementById('wine-sugar').value = 2.6;
  document.getElementById('wine-chlorides').value = 0.072;
  document.getElementById('wine-total-so2').value = 46;
  calculateWineQuality();
}

// Initial calculation on page load
document.addEventListener('DOMContentLoaded', () => {
  calculateHousePrice();
  calculateWineQuality();
});
