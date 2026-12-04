import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import AnalyticsDashboard from "./components/AnalyticsDashboard/AnalyticsDashboard";
import GridMap from "./components/GridMap/GridMap";
import Leaderboard from "./components/Leaderboard/Leaderboard";
import Sidebar from "./components/Sidebar/Sidebar";
import StatusBar from "./components/StatusBar/StatusBar";
import SummaryCard from "./components/SummaryCard/SummaryCard";
import { useGrid } from "./hooks/useGrid";
import { useSimulation } from "./hooks/useSimulation";
import { completionPct } from "./utils/calculations";

function RightPanel({ data }) {
  const status = data?.status || {};
  const summary = data?.summary || {};
  const done = status.done;
  const percent = completionPct(summary).toFixed(1);
  return (
    <div className="right-panel">
      <div className="panel">
        <div className="section-kicker">LIVE STATUS</div>
        <div className="meta-row"><span>Robot ID</span><b>R1</b></div>
        <div className="big-mono">({data?.entities?.robot?.x ?? 0}, {data?.entities?.robot?.y ?? 0})</div>
        <div className="meta-row"><span>Current Target</span><b>{String(status?.target || "N/A")}</b></div>
        <div className="meta-row"><span>Simulation State</span><b className={done ? "ok" : "live"}>{done ? "DONE" : "RUNNING"}</b></div>
        <div className="meta-row"><span>Completion</span><b>{percent}%</b></div>
      </div>
      <div className="panel">
        <div className="section-kicker">AGENT TELEMETRY</div>
        <div className="meta-row"><span>Collision Count</span><b>{status.collision_count ?? 0}</b></div>
        <div className="meta-row"><span>Efficiency</span><b>{Number(summary.efficiency_score || 0).toFixed(1)}</b></div>
      </div>
    </div>
  );
}

export default function App() {
  const sim = useSimulation();
  const grid = useGrid(sim.data?.config || sim.config, sim.data?.entities || {});
  const [collapsed, setCollapsed] = useState(false);
  const [leaderboardRows, setLeaderboardRows] = useState([]);

  useEffect(() => {
    const summary = sim.data?.summary;
    if (!summary || !sim.data?.status?.done) return;
    setLeaderboardRows((prev) => {
      const next = [...prev, summary];
      return next
        .sort((a, b) => b.efficiency_score - a.efficiency_score)
        .slice(0, 8);
    });
  }, [sim.data]);

  return (
    <div className="app-shell">
      <Sidebar
        config={sim.config}
        setConfig={sim.setConfig}
        loading={sim.loading}
        onInit={sim.initialize}
        onRun={sim.runFull}
        onStep={() => sim.step()}
        onReset={sim.reset}
        collapsed={collapsed}
        onToggle={() => setCollapsed((x) => !x)}
        isRunning={sim.isRunning}
      />
      <main className="main-area">
        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ staggerChildren: 0.05 }}>
          <StatusBar status={sim.data?.status} />
          <div className="status-banner">
            <span className={sim.data?.status?.done ? "ok-dot" : "live-dot"}>●</span>
            {sim.data?.status?.done ? "COMPLETED" : (sim.isRunning ? "R1 MOVING" : "READY")} — {sim.data?.status?.last_action || "—"} · {sim.data?.status?.last_event || "Ready"}
          </div>
          <GridMap grid={grid} lastOutcome={sim.data?.last_outcome} />
          <AnalyticsDashboard history={sim.history} score={sim.data?.summary?.efficiency_score || 0} />
          <SummaryCard done={!!sim.data?.status?.done} summary={sim.data?.summary} />
          <Leaderboard rows={leaderboardRows} />
          {sim.error ? <div className="error-box">{sim.error}</div> : null}
        </motion.div>
      </main>
      <RightPanel data={sim.data} />
    </div>
  );
}
