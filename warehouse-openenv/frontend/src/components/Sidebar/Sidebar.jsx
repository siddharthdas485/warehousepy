import { PanelLeftClose, PanelLeftOpen } from "lucide-react";

export default function Sidebar({
  config,
  setConfig,
  loading,
  onInit,
  onRun,
  onStep,
  onReset,
  collapsed,
  onToggle,
  isRunning
}) {
  const update = (key, value) => setConfig((prev) => ({ ...prev, [key]: value }));
  return (
    <aside className={`sidebar ${collapsed ? "collapsed" : ""}`}>
      <div>
        <div className="logo-row">
          <span className="dot-live" />
          <strong>{collapsed ? "⬡ AI" : "⬡ WAREHOUSE AI"}</strong>
          <button className="collapse-btn" onClick={onToggle} aria-label="Toggle sidebar">
            {collapsed ? <PanelLeftOpen size={14} /> : <PanelLeftClose size={14} />}
          </button>
        </div>
        {!collapsed ? <p className="muted">Neural Simulation Engine v2.0</p> : null}
      </div>

      <section style={{ display: collapsed ? "none" : "block" }}>
        <div className="section-kicker">CONFIGURATION</div>
        {[
          ["width", "Grid Width", 6, 24],
          ["height", "Grid Height", 6, 20],
          ["n_packages", "Packages", 1, 30],
          ["n_obstacles", "Obstacles", 0, 80],
          ["max_steps", "Max Steps", 30, 1400],
          ["speed", "Simulation Speed (ms)", 40, 600]
        ].map(([key, label, min, max]) => (
          <label className="control" key={key}>
            <span>{label}</span>
            <span className="mono-badge">{config[key]}</span>
            <input type="range" min={min} max={max} value={config[key]} onChange={(e) => update(key, Number(e.target.value))} />
          </label>
        ))}
      </section>

      <section style={{ display: collapsed ? "none" : "block" }}>
        <div className="section-kicker">AGENT</div>
        <label className="control">
          <span>Agent Type</span>
          <select value={config.agent_type} onChange={(e) => update("agent_type", e.target.value)}>
            <option>Smart Rule-Based Agent</option>
            <option>A* Auto-Pilot</option>
            <option>Manual</option>
          </select>
        </label>
        <label className="control">
          <span>Layout Seed</span>
          <input type="number" value={config.seed} onChange={(e) => update("seed", Number(e.target.value))} />
        </label>
        <label className="toggle">
          <input type="checkbox" checked={config.auto_run} onChange={(e) => update("auto_run", e.target.checked)} />
          Auto-run
        </label>
        <label className="toggle">
          <input type="checkbox" checked={config.show_trail} onChange={(e) => update("show_trail", e.target.checked)} />
          Show Path Trail
        </label>
      </section>

      <section className="controls">
        <button className="btn-primary" disabled={loading} onClick={onRun}>
          {collapsed ? (isRunning ? "⏸ PAUSE" : "▶ START") : (isRunning ? "⏸ PAUSE SIMULATION" : "▶ START SIMULATION")}
        </button>
        {!collapsed ? (
          <>
            <button className="btn-outline" disabled={loading} onClick={onInit}>⟳ Initialize Warehouse</button>
            <button className="btn-outline" disabled={loading} onClick={() => onReset(true)}>⊞ Generate New Layout</button>
            <button className="btn-ghost" disabled={loading} onClick={() => onReset(false)}>◼ Reset</button>
            <button className="btn-ghost" disabled={loading} onClick={() => onReset(true)}>⊕ Reset + New Layout</button>
            <button className="btn-ghost" disabled={loading} onClick={onStep}>⏭ Step Once</button>
          </>
        ) : null}
      </section>
    </aside>
  );
}
