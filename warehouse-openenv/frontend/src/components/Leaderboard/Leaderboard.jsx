export default function Leaderboard({ rows = [] }) {
  if (!rows.length) return null;
  const sorted = [...rows].sort((a, b) => b.efficiency_score - a.efficiency_score);
  return (
    <div className="panel">
      <div className="section-kicker">MINI LEADERBOARD</div>
      <table className="leaderboard">
        <thead>
          <tr>
            <th>Agent</th>
            <th>Efficiency</th>
            <th>Reward</th>
            <th>Steps</th>
            <th>Delivered</th>
            <th>Collisions</th>
            <th>Completion %</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row, idx) => (
            <tr key={`${row.agent}-${idx}`} className={idx === 0 ? "best-run" : ""}>
              <td>{row.agent}</td>
              <td>{Number(row.efficiency_score).toFixed(1)}</td>
              <td>{Number(row.total_reward).toFixed(2)}</td>
              <td>{row.steps}</td>
              <td>{row.delivered}</td>
              <td>{row.collisions}</td>
              <td>{Number(row.completion_pct).toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
