import {
  ChartNoAxesCombined,
  Clapperboard,
  Cpu,
  GitCompareArrows,
  History,
  Image,
  LayoutDashboard,
  Menu,
  X,
} from "lucide-react";
import { Component, lazy, type ReactNode, Suspense, useEffect, useRef, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router";
import { DEMO, REPOSITORY } from "./api/client";
import { ButtonLink, Empty, Loading, Notice, Page } from "./components/ui";
import { Overview } from "./pages/Overview";

// Each page is its own chunk, so the first load only fetches the overview.
const ImagePage = lazy(() => import("./pages/ImagePage"));
const VideoPage = lazy(() => import("./pages/VideoPage"));
const ComparePage = lazy(() => import("./pages/ComparePage"));
const ErrorsPage = lazy(() => import("./pages/ErrorsPage"));
const HistoryPage = lazy(() => import("./pages/HistoryPage"));
const SystemPage = lazy(() => import("./pages/SystemPage"));

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/image", label: "Image analysis", icon: Image },
  { to: "/video", label: "Video analysis", icon: Clapperboard },
  { to: "/compare", label: "Model comparison", icon: GitCompareArrows },
  { to: "/errors", label: "Error analysis", icon: ChartNoAxesCombined },
  { to: "/history", label: "History", icon: History },
  // The demo has no server whose hardware could be shown.
  ...(DEMO ? [] : [{ to: "/system", label: "System", icon: Cpu }]),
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

function Nav() {
  return (
    <ul className="space-y-0.5">
      {NAV.map(({ to, label, icon: Icon }) => (
        <li key={to}>
          <NavLink
            to={to}
            end={to === "/"}
            className={({ isActive }) =>
              `flex min-h-10 items-center gap-3 rounded-md px-3 text-sm transition-colors duration-150 ${
                isActive ? "bg-raised text-ink" : "text-soft hover:bg-raised/60 hover:text-ink"
              }`
            }
          >
            <Icon aria-hidden size={17} strokeWidth={1.75} />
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
  const main = useRef<HTMLElement>(null);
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

  return (
    <div className="lg:grid lg:grid-cols-[15rem_1fr]">
      <a
        href="#main"
        onClick={() => main.current?.focus()}
        className="sr-only z-50 rounded-md bg-ink px-4 py-2 text-page focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to content
      </a>

      <aside className="sticky top-0 hidden h-dvh flex-col border-r border-line px-3 py-5 lg:flex">
        <div className="mb-6 px-3">
          <Brand />
        </div>
        <nav aria-label="Main">
          <Nav />
        </nav>
        <div className="mt-auto px-3">
          <Disclaimer />
        </div>
      </aside>

      <header className="sticky top-0 z-30 border-b border-line bg-page lg:hidden">
        <div className="flex h-14 items-center justify-between px-4">
          <Brand />
          <button
            type="button"
            aria-label={menu ? "Close menu" : "Open menu"}
            aria-expanded={menu}
            aria-controls="mobile-menu"
            onClick={() => setMenu(!menu)}
            onKeyDown={(e) => e.key === "Escape" && setMenu(false)}
            className="-mr-2 flex size-10 items-center justify-center rounded-md hover:bg-raised"
          >
            {menu ? <X aria-hidden size={20} /> : <Menu aria-hidden size={20} />}
          </button>
        </div>
        {menu && (
          <nav
            id="mobile-menu"
            aria-label="Main"
            className="absolute inset-x-0 border-b border-line bg-page px-2 pb-4 shadow-xl shadow-black/50"
          >
            <Nav />
            <div className="mt-3 px-3">
              <Disclaimer />
            </div>
          </nav>
        )}
      </header>

      <main id="main" ref={main} tabIndex={-1} className="min-w-0 outline-none">
        {DEMO && (
          <p className="border-b border-line bg-panel px-4 py-2.5 text-sm text-soft sm:px-8">
            <strong className="font-semibold text-ink">Demo with recorded results.</strong> Every
            prediction and timing was measured on an RTX 5060 laptop.{" "}
            <a href={REPOSITORY} className="text-ink underline underline-offset-4">
              Run it locally
            </a>{" "}
            to use your own images and videos.
          </p>
        )}
        <Boundary key={page}>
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
        </Boundary>
      </main>
    </div>
  );
}
