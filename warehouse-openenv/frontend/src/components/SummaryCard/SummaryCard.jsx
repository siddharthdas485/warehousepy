export default function SummaryCard({ done, summary }) {
  if (!done) return null;
  const payload = JSON.stringify(summary || {}, null, 2);
  return (
    <div className="panel summary">
      <div className="section-kicker">● SIMULATION COMPLETE</div>
      <div className="summary-grid">
        <div><span>Steps</span><strong>{summary?.steps ?? 0}</strong></div>
        <div><span>Reward</span><strong>{Number(summary?.total_reward || 0).toFixed(2)}</strong></div>
        <div><span>Delivered</span><strong>{summary?.delivered ?? 0}</strong></div>
        <div><span>Collisions</span><strong>{summary?.collisions ?? 0}</strong></div>
        <div><span>Efficiency</span><strong>{Number(summary?.efficiency_score || 0).toFixed(1)}</strong></div>
      </div>
      <div className="insight-box">{summary?.ai_message || "Simulation complete."}</div>
      <a
        className="btn-outline inline"
        href={`data:application/json;charset=utf-8,${encodeURIComponent(payload)}`}
        download="warehouse_summary.json"
      >
        Export Results
      </a>
    </div>
  );
}
