async function suggest() {
  const box = document.getElementById('ingredients');
  const resEl = document.getElementById('result');
  const ingredients = box.value.trim();
  if (!ingredients) return;
  resEl.classList.remove('hidden');
  resEl.innerHTML = '<em>Thinking...</em>';
  try {
    const resp = await fetch('/api/suggest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ingredients })
    });
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    const data = await resp.json();
    const steps = (data.steps || []).map((s, i) => `<li>${i+1}. ${s}</li>`).join('');
    const ings = (data.ingredients || []).map((s) => `<li>${s}</li>`).join('');
    resEl.innerHTML = `
      <h2>${data.title || 'Recipe'}</h2>
      <p><strong>Time:</strong> ${data.time || '—'} &nbsp; <strong>Servings:</strong> ${data.servings || '—'}</p>
      <h3>Ingredients</h3>
      <ul>${ings}</ul>
      <h3>Steps</h3>
      <ol>${steps}</ol>
    `;
  } catch (e) {
    resEl.innerHTML = `<span style="color:#fca5a5">Error: ${e}</span>`;
  }
}

window.addEventListener('DOMContentLoaded', () => {
  document.getElementById('go').addEventListener('click', suggest);
  document.getElementById('ingredients').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') suggest();
  });
});
