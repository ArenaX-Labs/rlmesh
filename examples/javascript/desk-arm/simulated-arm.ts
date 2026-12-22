// Stands in for a real arm: four joints that move at a limited speed, and a camera that sees them.

const WIDTH = 480;
const HEIGHT = 360;
const TOP_SPEED = 1.5; // radians per second
const LINKS = [80, 75, 60, 40]; // pixels

export class SimulatedArm {
  opening = 1;
  #angles = [0, 0.6, 0.7, 0.4];
  #targets = [...this.#angles];
  #movedAt = performance.now();

  angles(): number[] {
    const now = performance.now();
    const reach = (TOP_SPEED * (now - this.#movedAt)) / 1000;
    this.#movedAt = now;
    this.#angles = this.#angles.map((angle, joint) => {
      const left = (this.#targets[joint] ?? angle) - angle;
      return angle + Math.max(-reach, Math.min(reach, left));
    });
    return this.#angles;
  }

  moveTo(targets: Iterable<number>) {
    this.#targets = [...targets];
  }

  hold() {
    this.#targets = [...this.#angles];
  }

  setOpening(opening: number) {
    this.opening = opening;
  }

  /** The arm from the side, as RGB. */
  photograph(): Uint8Array {
    const image = new Uint8Array(WIDTH * HEIGHT * 3).fill(238);
    let [x, y, heading] = [WIDTH / 2, HEIGHT - 30, -Math.PI / 2];
    this.#angles.forEach((angle, joint) => {
      heading += angle;
      const length = LINKS[joint] ?? 0;
      drawLink(image, { x, y, heading, length, thickness: 9 - joint });
      x += Math.cos(heading) * length;
      y += Math.sin(heading) * length;
    });
    for (const side of [-1, 1]) {
      drawLink(image, {
        x,
        y,
        heading: heading + side * (0.2 + this.opening * 0.5),
        length: 22,
        thickness: 3,
      });
    }
    return image;
  }
}

/** Draws a line with round ends, by stamping discs along it. */
function drawLink(
  image: Uint8Array,
  link: { x: number; y: number; heading: number; length: number; thickness: number },
) {
  for (let along = 0; along <= link.length; along += 2) {
    const [centreX, centreY] = [
      link.x + Math.cos(link.heading) * along,
      link.y + Math.sin(link.heading) * along,
    ];
    for (let dy = -link.thickness; dy <= link.thickness; dy++) {
      for (let dx = -link.thickness; dx <= link.thickness; dx++) {
        const [x, y] = [Math.round(centreX + dx), Math.round(centreY + dy)];
        const inside =
          dx * dx + dy * dy <= link.thickness ** 2 && x >= 0 && x < WIDTH && y >= 0 && y < HEIGHT;
        if (inside) image.set([45, 90, 200], (y * WIDTH + x) * 3);
      }
    }
  }
}
