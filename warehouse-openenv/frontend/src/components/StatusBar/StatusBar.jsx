import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import { AlertTriangle, Boxes, Coins, Footprints, PackageOpen } from "lucide-react";

const statsDef = [
  { key: "step_count", label: "TOTAL STEPS", icon: Footprints, color: "var(--accent-cyan)" },
  { key: "delivered_packages", label: "PACKAGES DELIVERED", icon: PackageOpen, color: "var(--accent-green)" },
  { key: "total_reward", label: "TOTAL REWARD", icon: Coins, color: "var(--accent-orange)" },
  { key: "remaining_packages", label: "REMAINING", icon: Boxes, color: "var(--accent-purple)" },
  { key: "collision_count", label: "COLLISION COUNT", icon: AlertTriangle, color: "var(--accent-red)" }
];

export default function StatusBar({ status }) {
  function CountValue({ value, decimals = 0 }) {
    const [display, setDisplay] = useState(0);
    useEffect(() => {
      const start = display;
      const end = Number(value || 0);
      const duration = 280;
      const startTs = performance.now();
      let rafId = 0;
      const animate = (ts) => {
        const p = Math.min(1, (ts - startTs) / duration);
        setDisplay(start + (end - start) * p);
        if (p < 1) rafId = requestAnimationFrame(animate);
      };
      rafId = requestAnimationFrame(animate);
      return () => cancelAnimationFrame(rafId);
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [value]);
    return <>{display.toFixed(decimals)}</>;
  }

  return (
    <div className="stat-grid">
      {statsDef.map((item) => {
        const Icon = item.icon;
        const value = status?.[item.key] ?? 0;
        return (
          <motion.div key={item.key} className="stat-card" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
            <div className="top-accent" style={{ background: item.color }} />
            <div className="stat-label">
              <Icon size={14} /> {item.label}
            </div>
            <div className="stat-value">
              {typeof value === "number" ? <CountValue value={value} decimals={item.key === "total_reward" ? 2 : 0} /> : value}
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}
