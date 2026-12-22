import { Logo } from "@/components/brand/Logo";
import Link from "next/link";
import { getSearchIndex } from "@/lib/content";
import { NavMenu, Search } from "./Search";
import { SITE_NAME } from "@/lib/site";

const NAV_LINKS = [
  { href: "/courses", label: "Courses" },
  { href: "/#paths", label: "Paths" },
  { href: "/map", label: "Map" },
  { href: "/progress", label: "Progress" },
  { href: "/about", label: "About" },
];

/**
 * M3 small top app bar. Wide screens: wordmark, inline nav, search bar.
 * Narrow screens: wordmark and menu button on the first row, search on the second;
 * the menu button opens the nav as a list below the bar.
 */
export function Header() {
  const items = getSearchIndex();
  return (
    <header className="top-bar">
      <div className="top-bar__inner">
        <Link href="/" className="wordmark" aria-label={`${SITE_NAME} home`}>
          <Logo className="wordmark__mark" />
          <span className="wordmark__text">{SITE_NAME}</span>
        </Link>
        <nav className="top-bar__nav" aria-label="Main">
          {NAV_LINKS.map((link) => (
            <Link key={link.href} href={link.href} className="top-bar__link">
              {link.label}
            </Link>
          ))}
        </nav>
        <div className="top-bar__search">
          <Search items={items} />
        </div>
        <NavMenu links={NAV_LINKS} />
      </div>
    </header>
  );
}
