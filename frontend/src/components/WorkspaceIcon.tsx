const paths = {
  scan: "M4 4h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H10l-4 3v-3H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Zm2 5h12M6 13h8",
  settings: "M3 6h7m4 0h7M3 12h12m4 0h2M3 18h3m4 0h11M10 4v4m5 2v4M6 16v4",
  edit: "m4 15-1 6 6-1L21 8l-5-5L4 15Zm10-10 5 5",
  file: "M5 3h9l5 5v13H5V3Zm9 0v6h5",
  books: "M3 4h4v16H3zm7 0h4v16h-4zm6 1 4-1 3 15-4 1z",
  refresh: "M19 8a8 8 0 1 0 1 8M19 3v5h-5",
  down: "m6 9 6 6 6-6",
  left: "m15 5-6 7 6 7",
  add: "M12 8v8m-4-4h8m5 0a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z",
  send: "M21 3 3 10l7 4 4 7 7-18ZM10 14 21 3",
};

export function WorkspaceIcon({ name }: { name: keyof typeof paths }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d={paths[name]} />
    </svg>
  );
}
