// The camera's picture: 128 by 64 pixels of RGB, the track from -3 to 3 metres.
const WIDTH = 128;
const HEIGHT = 64;

export function drawTrack({ position, flag }: { position: number; flag: number }): Uint8Array {
  const image = new Uint8Array(HEIGHT * WIDTH * 3).fill(245);
  fill(image, { centre: 0, width: WIDTH, top: 50, bottom: 52, colour: [90, 90, 90] });
  fill(image, { centre: flag, width: 2, top: 20, bottom: 50, colour: [30, 150, 80] });
  fill(image, { centre: position, width: 14, top: 42, bottom: 50, colour: [40, 90, 210] });
  return image;
}

/** A rectangle whose middle is `centre` metres along the track. The rest is in pixels. */
interface Rectangle {
  centre: number;
  width: number;
  top: number;
  bottom: number;
  colour: [red: number, green: number, blue: number];
}

function fill(image: Uint8Array, box: Rectangle) {
  const middle = ((box.centre + 3) / 6) * WIDTH;
  const left = Math.max(0, Math.round(middle - box.width / 2));
  const right = Math.min(WIDTH, Math.round(middle + box.width / 2));
  for (let y = box.top; y < box.bottom; y++) {
    for (let x = left; x < right; x++) image.set(box.colour, (y * WIDTH + x) * 3);
  }
}
