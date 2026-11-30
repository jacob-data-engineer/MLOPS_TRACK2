# Illustrated Track2 user guide

The deliverable is [Track2_User_Guide.docx](../../web/public/guides/Track2_User_Guide.docx), also linked from the application's Help page.

The 30-page guide contains 22 code-derived interface illustrations and diagrams. They use sample data and are explicitly not live screenshots. It covers the normal operator workflow, the secondary routes, troubleshooting and reproducibility.

## Source and review scope

`source_inventory.json` inventories 497 tracked code/configuration files (118,561 lines) at source commit `d6e0ed4972d7bccf083e4e8a65f0ad9af6e2ab13`. It records paths, hashes, line counts and top-level Python definitions. `chapter_sources.json` identifies the implementations reviewed for each chapter. This was an inventory plus targeted behavioral tracing, not an exhaustive line-by-line audit or a live test of every branch.

No collection, training, registration or export jobs were started for documentation examples. The browser connector was unavailable, so the pictures were drawn from the controls and behavior in the implementation.

## Update the guide

Edit `content.py` for text and tables. Edit `scripts/build_user_guide.py` for layout and illustrations. The prose and tables in the Word output are editable; the illustration source is retained here for regeneration.

With Python, python-docx and Pillow available:

```powershell
python scripts/build_user_guide.py
```

The normal build uses the checked-in, visually verified illustrations. To redraw them after changing illustration code:

```powershell
python scripts/build_user_guide.py --regenerate-illustrations
```

The illustration builder uses Segoe UI from Windows Fonts. Bulk redraw stalled in this workstation's image runtime during authoring; the checked-in illustrations are complete and the normal document rebuild was verified byte-for-byte inside the DOCX package. Rebuild the source inventory only when deliberately reviewing a new source snapshot:

```powershell
python scripts/build_user_guide_inventory.py
```

Render the DOCX and inspect every page after a change. The contents page uses explicit page numbers, so confirm the 30-page layout or update its references. This edition was rendered with Microsoft Word, checked as page images, and validated for package integrity, embedded images and source-reference paths. The frontend TypeScript and production build passed. Vite's existing large-bundle advisory remains.

The guide is a static public asset. Deploy its file together with the Help frontend; no backend or worker restart is required for this documentation update.
