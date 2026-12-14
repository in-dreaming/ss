export const sunRadiusDeg = .266;

// Visible area of a circular solar disk cut by a horizontal edge.
export function visibleSolarDisk(heightDeg) {
  const x = Math.min(1, Math.max(-1, heightDeg / sunRadiusDeg));
  return (Math.acos(-x) + x * Math.sqrt(1 - x*x)) / Math.PI;
}

// The plate has no GPS or date. Place its measured morning sun due east
// on a representative 32°N orbit; morning and reverse then share one path.
export function createPassSolarOrbit(morning) {
  const radians = Math.PI / 180;
  const latitude = 32 * radians;
  const declination = Math.asin(Math.sin(latitude) * morning.y);
  const cosLat = Math.cos(latitude), sinLat = Math.sin(latitude);
  const cosDec = Math.cos(declination), sinDec = Math.sin(declination);
  const eastBearing = Math.atan2(morning.z, morning.x);
  const halfDay = Math.acos(-sinLat * sinDec / (cosLat * cosDec)) / (15 * radians);
  return {
    morningHour: 12 - Math.acos(morning.y * cosLat / cosDec) / (15 * radians),
    sunriseHour: 12 - halfDay,
    sunsetHour: 12 + halfDay,
    at(hour) {
      const h = (hour - 12) * 15 * radians;
      const y = Math.min(1, Math.max(-1, sinLat * sinDec + cosLat * cosDec * Math.cos(h)));
      const east = -cosDec * Math.sin(h);
      const north = cosLat * sinDec - sinLat * cosDec * Math.cos(h);
      const bearing = eastBearing + Math.atan2(north, east);
      const horizontal = Math.sqrt(Math.max(0, 1 - y*y));
      return { elevation: Math.asin(y) / radians, bearing,
        direction: [horizontal * Math.cos(bearing), y, horizontal * Math.sin(bearing)] };
    },
  };
}
