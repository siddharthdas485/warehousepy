const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `API request failed: ${response.status}`);
  }
  return response.json();
}

export const api = {
  status: () => request("/status"),
  initialize: (payload) => request("/initialize", { method: "POST", body: JSON.stringify(payload) }),
  step: (action = null) => request("/step", { method: "POST", body: JSON.stringify({ action }) }),
  runFull: () => request("/run_full", { method: "POST" }),
  reset: (newLayout = false) => request("/reset", { method: "POST", body: JSON.stringify({ new_layout: newLayout }) })
};
