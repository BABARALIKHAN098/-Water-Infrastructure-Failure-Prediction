function setTheme(value) {
  const dark = matchMedia('(prefers-color-scheme: dark)').matches
  document.documentElement.dataset.theme = value === 'system' ? (dark ? 'dark' : 'light') : value
}
setTheme(localStorage.getItem('theme') || 'system')
