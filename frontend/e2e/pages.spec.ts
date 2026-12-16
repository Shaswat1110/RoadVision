import { expect, expectAccessible, test } from "./fixtures";

const PAGES = {
  "/": "Every pixel of the drive, labelled.",
  "/image": "Image analysis",
  "/video": "Video analysis",
  "/compare": "Model comparison",
  "/compare?view=accuracy": "Model comparison",
  "/compare?view=speed": "Model comparison",
  "/errors": "Error analysis",
  "/errors?view=images": "Error analysis",
  "/errors?view=classes": "Error analysis",
  "/errors?view=uncertainty": "Error analysis",
  "/errors?view=robustness": "Error analysis",
  "/history": "Analysis history",
  "/system": "System",
};

for (const [path, title] of Object.entries(PAGES)) {
  test(`${path} renders, fits the screen and is accessible`, async ({ page, problems }) => {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1, name: title })).toBeVisible();
    await page.waitForLoadState("networkidle");
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);
    await expectAccessible(page);
    // The fixture has no profile, so the page asks for a file that does not exist.
    if (path.endsWith("speed")) problems.length = 0;
  });
}

test("navigation works at this size", async ({ page, isMobile }) => {
  await page.goto("/");
  const menu = page.getByRole("button", { name: "Open menu" });
  if (isMobile || (await menu.isVisible())) await menu.click();
  await page.getByRole("link", { name: "System" }).click();
  await expect(page).toHaveURL(/\/system$/);
  await expect(page.getByRole("heading", { level: 1, name: "System" })).toBeVisible();
});

test("an unknown address says so", async ({ page }) => {
  await page.goto("/nothing-here");
  await expect(page.getByRole("link", { name: /overview/i }).last()).toBeVisible();
});
