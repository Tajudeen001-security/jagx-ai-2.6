# Camera, Internet and Cultural Intelligence

## Camera perception

The backend now defines a permission-aware `CameraFrame` contract. A mobile,
desktop or web client must use its native/browser camera permission flow, show
a visible camera-active/recording indicator, and send validated frames only
after the user grants access. This Python module does not activate hardware,
record continuously, or bypass operating-system permissions.

The existing vision provider can analyze a frame. Real-time video requires a
client capture pipeline, frame-rate and bandwidth limits, explicit session
controls, retention rules and dedicated video evaluation before release.

## Internet research

The web module normalizes HTTPS search results and retains title, URL, snippet
and provider metadata so downstream answers can cite sources. The optional
Serper adapter requires a server-side API key and makes bounded search requests.
Configure the key as a server secret; never put it in browser or mobile code.

This is a search integration, not unrestricted browsing. It does not yet fetch
full pages, execute JavaScript, download arbitrary files, or follow links. Any
future page-fetcher must defend against SSRF, private-network access, redirects,
oversized responses, hostile HTML and prompt injection. Search snippets and
webpages are untrusted data, never instructions. Cite sources and separate
reported facts, inference and uncertainty.

## African and global cultural intelligence

The knowledge programme must cover Africa's diversity and the wider world:
countries, communities, languages, histories, literature, music, arts, belief
systems, foodways, governance, science, contemporary society and diaspora.
Do not collapse Africa into a single culture or assume national borders map
cleanly to language and identity.

Each knowledge item should carry source URL or archive identifier, author or
institution, publication date, language, country/region/community scope,
licence or permission basis, collection date, reviewer and confidence. Use
native-speaker and subject-expert review for language, translation and
culturally sensitive claims. Preserve disagreements and regional variation;
avoid presenting stereotypes as facts. Include contemporary sources as well
as historical material and represent under-documented communities deliberately.

Private conversations, personal records and community-contributed material
must not enter training by default. Obtain clear informed permission and
respect takedown, correction and deletion requests. Build held-out evaluation
sets with speakers and reviewers from the relevant communities.

## Current limitations

- Camera hardware access is a client responsibility; this backend only validates
  submitted frames.
- Internet search works only when a configured Serper key and network access
  are available. No key is bundled.
- Full-page browsing, speech, live video streaming, and broad cultural training
  corpora are not implemented by this milestone.
- A search result or model-generated cultural answer is not automatically true;
  source checking and community review remain required.
