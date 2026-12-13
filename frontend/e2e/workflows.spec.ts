import { expect, expectAccessible, sample, test } from "./fixtures";

test("image: upload, explore, download, reopen, delete", async ({ page }) => {
  await page.goto("/image");
  await page.locator("input[type=file]").setInputFiles(sample("upload.png"));
  await expect(page).toHaveURL(/\/image\/\w+/);
  const overlay = page.locator("canvas").first();
  await expect(overlay).toBeVisible();
  await expectAccessible(page);

  // Display controls work on stored class IDs: no request may reach the model again.
  let posts = 0;
  page.on("request", (r) => (posts += Number(r.method() === "POST")));
  const alpha = () =>
    overlay.evaluate((c: HTMLCanvasElement) => {
      const copy = new OffscreenCanvas(c.width, c.height);
      const context = copy.getContext("2d", { willReadFrequently: true })!;
      context.drawImage(c, 0, 0);
      const { data } = context.getImageData(0, 0, c.width, c.height);
      return data.reduce((sum, v, i) => (i % 4 === 3 ? sum + v : sum), 0);
    });
  await expect.poll(alpha).toBeGreaterThan(0);
  for (const box of await page.getByRole("checkbox", { name: /road|lane|undriv|movable|my car/ }).all())
    await box.uncheck();
  await expect.poll(alpha).toBe(0);
  await page.getByText("Confidence", { exact: true }).click();
  await expect.poll(alpha).toBeGreaterThan(0);
  expect(posts).toBe(0);

  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Overlay (PNG)" }).click();
  expect((await download).suggestedFilename()).toMatch(/\.png$/);

  await page.goto("/history?q=upload");
  await page.getByRole("link", { name: "upload.png" }).first().click();
  await expect(page.locator("canvas").first()).toBeVisible();

  await page.goto("/history?q=upload");
  await page.getByRole("button", { name: "Delete upload.png" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Keep it" }).click();
  await expect(page.getByRole("button", { name: "Delete upload.png" })).toBeVisible();
  await page.getByRole("button", { name: "Delete upload.png" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
  await expect(page.getByText("No analysis matches these filters")).toBeVisible();
});

test("image: a broken file gives a clear message and keeps the page usable", async ({
  page,
  problems,
}) => {
  await page.goto("/image");
  await page.locator("input[type=file]").setInputFiles(sample("broken.png"));
  await expect(page.getByRole("alert")).toContainText(/image/i);
  // The browser itself logs the 4xx response.
  expect(problems.every((p) => p.includes("status of 4"))).toBe(true);
  problems.length = 0;
  await page.locator("input[type=file]").setInputFiles(sample("upload.png"));
  await expect(page).toHaveURL(/\/image\/\w+/);
});

test("image: the chosen model survives a run", async ({ page }) => {
  await page.goto("/image");
  await page.getByLabel("Model").selectOption("deeplabv3plus");
  await page.locator("input[type=file]").setInputFiles(sample("upload.png"));
  await expect(page).toHaveURL(/\/image\/\w+/);
  await expect(page.getByLabel("Model")).toHaveValue("deeplabv3plus");
});

test("comparison: a labelled sample shows who is right", async ({ page }) => {
  await page.goto("/compare");
  await page.locator("li button:has(img)").first().click();
  await expect(page).toHaveURL(/\/compare\/\w+/);
  await expect(page.getByRole("heading", { name: /of pixels differ/ })).toBeVisible();
  await page.getByText("Who is right").click();
  await expect(page.getByText("Both are wrong, differently")).toBeVisible();
  await expectAccessible(page);
});

test("video: process, play in sync, switch layout", async ({ page }) => {
  await page.goto("/video");
  await page.locator("input[type=file]").setInputFiles(sample("clip.mp4"));
  await page.getByRole("button", { name: "Process video" }).click();
  await expect(page).toHaveURL(/\/video\/\w+/);
  await page.getByRole("button", { name: "Play" }).click({ timeout: 60_000 });
  await expectAccessible(page);
  const times = () =>
    page.evaluate(() => [...document.querySelectorAll("video")].map((v) => v.currentTime));
  await expect.poll(async () => Math.min(...(await times()))).toBeGreaterThan(0.5);
  await page.getByRole("button", { name: "Pause" }).click();
  const [a, b] = (await times()) as [number, number];
  expect(Math.abs(a - b)).toBeLessThan(0.1);
  await page.getByText("Side by side").click();
  await expect.poll(async () => Math.min(...(await times()))).toBeGreaterThan(0.5);
});

test("video: cancel a running job", async ({ page }) => {
  await page.goto("/video");
  await page.locator("input[type=file]").setInputFiles(sample("clip.mp4"));
  await page.getByLabel("Input size").selectOption({ index: 2 });
  await page.getByRole("button", { name: "Process video" }).click();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("status")).toContainText("Cancelled");
  await page.goto("/history?status=cancelled");
  await expect(page.getByRole("link", { name: "clip.mp4" }).first()).toBeVisible();
});

test("errors: filters live in the URL and open a detail view", async ({ page }) => {
  await page.goto("/errors?view=images");
  await page.getByLabel("Rank by").selectOption("lane markings");
  await page.getByLabel("Order").selectOption("desc");
  await expect(page).toHaveURL(/sort=lane.markings&order=desc/);
  await page.reload();
  await expect(page.getByLabel("Rank by")).toHaveValue("lane markings");
  await page.getByRole("button", { name: /Open image ranked 1,/ }).click();
  await expect(page.getByRole("dialog").getByRole("img", { name: "True label" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toBeHidden();
});
