import { Component, lazy, type ReactNode, Suspense, useEffect, useRef, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router";
import { DEMO, REPOSITORY } from "./api/client";
import { ButtonLink, Empty, Glide, Loading, Notice, Page } from "./components/ui";
import { useRipple } from "./lib/ripple";
import { useScrollReveal } from "./lib/scroll";
import { Overview } from "./pages/Overview";

// Each page is its own chunk, so the first load only fetches the overview.
const ImagePage = lazy(() => import("./pages/ImagePage"));
const VideoPage = lazy(() => import("./pages/VideoPage"));
const ComparePage = lazy(() => import("./pages/ComparePage"));
const ErrorsPage = lazy(() => import("./pages/ErrorsPage"));
const HistoryPage = lazy(() => import("./pages/HistoryPage"));
const SystemPage = lazy(() => import("./pages/SystemPage"));

const NAV = [
  { to: "/", label: "Overview" },
  { to: "/image", label: "Photo" },
  { to: "/video", label: "Video" },
  { to: "/compare", label: "Compare" },
  { to: "/errors", label: "Errors" },
  { to: "/history", label: "History" },
  // The demo has no server whose hardware could be shown.
  ...(DEMO ? [] : [{ to: "/system", label: "System" }]),
];

class Boundary extends Component<{ children: ReactNode }, { error: unknown }> {
  state = { error: null };
  static getDerivedStateFromError(error: unknown) {
    return { error };
  }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="p-8">
        <Notice error={this.state.error} />
      </div>
    );
  }
}

function Brand() {
  return (
    <span className="flex items-center gap-2.5 font-semibold" translate="no">
      <img src="/favicon.svg" alt="" width="26" height="26" />
      RoadVision
    </span>
  );
}

function Nav({ stacked }: { stacked?: boolean }) {
  return (
    <ul className={`relative isolate ${stacked ? "space-y-0.5" : "flex items-center gap-1"}`}>
      <Glide target="[aria-current=page]" className="rounded-full bg-white/12" />
      {NAV.map(({ to, label }) => (
        <li key={to} className={stacked ? "menu-item" : undefined}>
          <NavLink
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              `relative flex min-h-10 items-center rounded-full px-4 text-sm transition-[color,background-color,scale] duration-200 ease-settle active:scale-[0.97] ${
                isActive ? "text-ink" : "text-ink/75 hover:bg-white/8 hover:text-ink"
              }`
            }
          >
            <span data-ripple-host aria-hidden className="absolute inset-0 overflow-hidden rounded-full" />
            {label}
          </NavLink>
        </li>
      ))}
    </ul>
  );
}

function Disclaimer() {
  return (
    <p className="text-[0.8125rem] leading-snug text-faint">
      Offline research tool. Not for vehicle control or any safety-critical driving decision.
    </p>
  );
}

export function App() {
  const { pathname } = useLocation();
  const [menu, setMenu] = useState(false);
  const [bannerOpen, setBannerOpen] = useState(() => {
    try {
      return sessionStorage.getItem("demo-banner") !== "closed";
    } catch {
      return true;
    }
  });
  const closeBanner = () => {
    setBannerOpen(false);
    try {
      sessionStorage.setItem("demo-banner", "closed");
    } catch {
      /* storage unavailable: the banner just stays closed until reload */
    }
  };
  const main = useRef<HTMLElement>(null);
  useRipple();
  useScrollReveal();
  const [shown, setShown] = useState(pathname);
  if (shown !== pathname) {
    setShown(pathname);
    setMenu(false);
  }
  // The page, without a result ID: opening a result must not reset the chosen settings.
  const page = pathname.split("/")[1];
  useEffect(() => {
    // Braces matter: newer browsers return a promise here, which React would take for a cleanup.
    window.scrollTo(0, 0);
  }, [page]);

  const home = pathname === "/";
  return (
    <div className="relative flex min-h-dvh flex-col">
      <a
        href="#main"
        onClick={() => main.current?.focus()}
        className="sr-only z-50 rounded-full bg-ink px-4 py-2 text-page focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to content
      </a>

      {DEMO && bannerOpen && (
        <div className="flex items-start gap-3 border-b border-line bg-panel px-4 py-2.5 text-sm text-soft sm:px-8">
          <p className="min-w-0 flex-1">
            <strong className="font-semibold text-ink">Demo with recorded results.</strong> If you want to
            see it on your device,{" "}
            <a href={REPOSITORY} className="text-ink underline underline-offset-4">
              run it locally
            </a>
            .
          </p>
          <button
            type="button"
            onClick={closeBanner}
            aria-label="Dismiss this notice"
            className="-my-1.5 -mr-2 grid size-9 shrink-0 place-items-center rounded-full text-soft transition-colors hover:bg-line hover:text-ink"
          >
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" aria-hidden="true">
              <path d="M2 2l10 10M12 2L2 12" />
            </svg>
          </button>
        </div>
      )}

      <div className={home ? "relative" : "contents"}>
        <header
          className={`z-30 ${
            home
              ? "absolute inset-x-0 top-0"
              : "sticky top-0 border-b border-line bg-page/85 backdrop-blur-md"
          }`}
        >
          <div className="flex h-16 items-center justify-between px-5 sm:px-8">
            <Brand />
            <nav aria-label="Main" className="hidden lg:block">
              <Nav />
            </nav>
            <button
              type="button"
              aria-label={menu ? "Close menu" : "Open menu"}
              aria-expanded={menu}
              aria-controls="mobile-menu"
              onClick={() => setMenu(!menu)}
              onKeyDown={(e) => e.key === "Escape" && setMenu(false)}
              className="-mr-2 flex size-11 items-center justify-center rounded-full hover:bg-white/10 lg:hidden"
            >
              <span aria-hidden className="burger" data-open={menu}>
                <i />
                <i />
                <i />
              </span>
            </button>
          </div>
          <nav
            id="mobile-menu"
            aria-label="Main"
            data-open={menu}
            className="menu absolute inset-x-3 rounded-2xl border border-line-strong bg-panel/95 p-2 shadow-xl shadow-black/60 backdrop-blur-md lg:hidden"
          >
            <Nav stacked />
          </nav>
        </header>

        <main id="main" ref={main} tabIndex={-1} className="min-w-0 outline-none">
        <Boundary key={page}>
          <div className="page-in">
          <Suspense
            fallback={
              <div className="p-8">
                <Loading />
              </div>
            }
          >
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/image/:id?" element={<ImagePage />} />
              <Route path="/video/:id?" element={<VideoPage />} />
              <Route path="/compare/:id?" element={<ComparePage />} />
              <Route path="/errors" element={<ErrorsPage />} />
              <Route path="/history" element={<HistoryPage />} />
              {!DEMO && <Route path="/system" element={<SystemPage />} />}
              <Route
                path="*"
                element={
                  <Page title="Page not found">
                    <Empty title="There is nothing at this address.">
                      <ButtonLink to="/">Go to the overview</ButtonLink>
                    </Empty>
                  </Page>
                }
              />
            </Routes>
          </Suspense>
          </div>
        </Boundary>
        </main>
      </div>
      <footer className="mt-auto border-t border-line px-5 py-6 sm:px-8">
        <Disclaimer />
      </footer>
    </div>
  );
}
