export const sunRadiusDeg: number;
export function visibleSolarDisk(heightDeg: number): number;
export function createPassSolarOrbit(morning: {x: number; y: number; z: number}): {
  morningHour: number;
  sunriseHour: number;
  sunsetHour: number;
  at(hour: number): {elevation: number; bearing: number; direction: [number, number, number]};
};
