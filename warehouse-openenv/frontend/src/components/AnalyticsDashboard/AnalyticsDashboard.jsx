import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { efficiencyLabel } from "../../utils/calculations";

function ChartCard({ title, children }) {
  return (
    <div className="chart-card">
      <div className="section-kicker">{title}</div>
      {children}
    </div>
  );
}

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <div className="tip-label">Step {label}</div>
      {payload.map((p) => (
        <div key={p.name} className="tip-row">
          <span>{p.name}</span>
          <strong>{Number(p.value || 0).toFixed(2)}</strong>
        </div>
      ))}
    </div>
  );
}

export default function AnalyticsDashboard({ history = [], score = 0 }) {
  const rating = efficiencyLabel(score);
  return (
    <div className="analytics-wrap">
      <div className="section-title-line">ANALYTICS DASHBOARD</div>
      <div className="charts-grid">
        <ChartCard title="Total Reward Trajectory">
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={history}>
              <CartesianGrid stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#61718e" />
              <YAxis stroke="#61718e" />
              <Tooltip content={<CustomTooltip />} />
              <Area type="monotone" dataKey="total_reward" stroke="#00D4FF" fill="rgba(0,212,255,0.22)" />
            </AreaChart>
          </ResponsiveContainer>
        </ChartCard>
        <ChartCard title="Delivery Progress">
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={history}>
              <CartesianGrid stroke="rgba(255,59,92,0.08)" />
              <XAxis dataKey="step" stroke="#61718e" />
              <YAxis stroke="#61718e" />
              <Tooltip content={<CustomTooltip />} />
              <Line type="stepAfter" dataKey="deliveries_cum" stroke="#FF4D9A" strokeWidth={3} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>
        <ChartCard title="Collision Trend">
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={history}>
              <CartesianGrid stroke="rgba(255,59,92,0.08)" />
              <XAxis dataKey="step" stroke="#61718e" />
              <YAxis stroke="#61718e" />
              <Tooltip content={<CustomTooltip />} />
              <Line type="monotone" dataKey="collision_count" stroke="#FF3B5C" strokeWidth={3} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>
        <ChartCard title="Remaining Packages">
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={history}>
              <CartesianGrid stroke="rgba(0,212,255,0.08)" />
              <XAxis dataKey="step" stroke="#61718e" />
              <YAxis stroke="#61718e" />
              <Tooltip content={<CustomTooltip />} />
              <Area type="monotone" dataKey="remaining_packages" stroke="#00D4FF" fill="rgba(0,212,255,0.16)" />
            </AreaChart>
          </ResponsiveContainer>
        </ChartCard>
      </div>
      <div className="efficiency-card">
        <div className="section-kicker">Efficiency Score</div>
        <div className="eff-score">{Number(score || 0).toFixed(1)}</div>
        <div className="eff-badge" style={{ color: rating.color, borderColor: rating.color }}>{rating.label}</div>
      </div>
    </div>
  );
}
