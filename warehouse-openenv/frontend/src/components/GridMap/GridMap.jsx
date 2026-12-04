import { motion } from "framer-motion";
import { Bot, Box, Target } from "lucide-react";

function CellIcon({ cell }) {
  if (cell.type === "robot") return <Bot size={16} className="pulse-robot" />;
  if (cell.type === "package") return <Box size={15} />;
  if (cell.type === "delivery") return <Target size={15} />;
  if (cell.type === "obstacle") return <span className="xmark">X</span>;
  return null;
}

export default function GridMap({ grid, lastOutcome }) {
  const burst = lastOutcome?.picked_up ? "pickup-burst" : "";
  const flash = lastOutcome?.delivered ? "delivery-flash" : "";
  return (
    <div className={`panel grid-panel ${burst} ${flash}`}>
      <div className="section-kicker">GRID TOPOLOGY MAP</div>
      <div className="grid-wrap">
        <div className="coord-row">
          {Array.from({ length: grid.width }).map((_, i) => (
            <span key={`x-${i}`}>{i}</span>
          ))}
        </div>
        <div className="grid-matrix" style={{ gridTemplateColumns: `repeat(${grid.width}, minmax(20px, 1fr))` }}>
          {grid.cells.map((cell) => (
            <motion.div
              layout
              key={cell.key}
              className={`grid-cell ${cell.type}`}
              title={`${cell.type.toUpperCase()} @ (${cell.x}, ${cell.y})`}
              transition={{ duration: 0.22, type: "spring", damping: 20, stiffness: 220 }}
            >
              <CellIcon cell={cell} />
              {cell.type === "package" && cell.packageItem ? <span className="pkg-id">{cell.packageItem.id}</span> : null}
              {cell.type === "robot" ? <span className="robot-id">R1</span> : null}
            </motion.div>
          ))}
        </div>
      </div>
      <div className="legend-row">
        <span><i className="legend-dot robot" /> Robot</span>
        <span><i className="legend-dot package" /> Package</span>
        <span><i className="legend-dot delivery" /> Delivery</span>
        <span><i className="legend-dot obstacle" /> Obstacle</span>
        <span><i className="legend-dot trail" /> Path</span>
      </div>
    </div>
  );
}
