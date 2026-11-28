# Astryx theme (vendored)

Copied unchanged from [Astryx](https://github.com/meta/astryx) 0.7.17, MIT licensed, so the page uses its design tokens without a build step or a CDN:

| File | Source |
| :--- | :--- |
| `theme.css` | `@astryxdesign/theme-neutral/dist/theme.css` |
| `fonts.css`, `fonts/*.woff2` | `@astryxdesign/theme-neutral/fonts.css` and `fonts/` (Figtree, SIL Open Font License: `fonts/figtree.LICENSE.txt`) |
| `reset.css` | `@astryxdesign/core/src/reset.css` |

The React components are not used. `web/index.html` reads the tokens (`var(--color-*)`, `--radius-*`, `--shadow-*`, `--text-*`) and styles its own elements after Astryx Button, Card, Banner, Badge and SegmentedControl. To update, copy the same files from a newer release and check the page in light and dark mode.
