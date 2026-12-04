export function useGrid(config, entities) {
  const width = config?.width ?? 12;
  const height = config?.height ?? 10;
  const cells = [];
  const obstacleSet = new Set((entities?.obstacles || []).map((x) => `${x.x}:${x.y}`));
  const deliverySet = new Set((entities?.delivery_zones || []).map((x) => `${x.x}:${x.y}`));
  const packageMap = new Map((entities?.packages || []).map((x) => [`${x.x}:${x.y}`, x]));
  const robotKey = entities?.robot ? `${entities.robot.x}:${entities.robot.y}` : null;
  const showTrail = Boolean(config?.show_trail);
  const trailSet = new Set((showTrail ? (entities?.trail || []) : []).map((x) => `${x.x}:${x.y}`));

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const key = `${x}:${y}`;
      let type = "empty";
      if (obstacleSet.has(key)) type = "obstacle";
      if (deliverySet.has(key)) type = "delivery";
      if (packageMap.has(key)) type = "package";
      if (trailSet.has(key) && type === "empty") type = "trail";
      if (robotKey === key) type = "robot";
      cells.push({ x, y, key, type, packageItem: packageMap.get(key) });
    }
  }
  return { width, height, cells };
}
