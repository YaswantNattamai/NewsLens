const PALETTE = ["#2b4570", "#a63d40", "#57684a", "#8a6d3b", "#5b4a72"];
const DARK_PALETTE = ["#9ebef0", "#ee9598", "#adc79a", "#e0bf82", "#c4ace5"];

/**
 * Stable color per source, based on alphabetical order so the same source
 * always gets the same color across reloads and across every panel on the
 * page (the stamp tag is the page's one recurring signature element).
 */
export function assignSourceColors(sources, theme = "light") {
  const palette = theme === "dark" ? DARK_PALETTE : PALETTE;
  const sorted = [...sources].sort();
  const map = {};
  sorted.forEach((source, i) => {
    map[source] = palette[i % palette.length];
  });
  return map;
}
