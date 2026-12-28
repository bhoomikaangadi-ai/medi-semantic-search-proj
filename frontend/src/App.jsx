
import React, { useEffect, useState } from 'react';
import {
  Activity,
  Bot,
  Database,
  FileSearch,
  HeartPulse,
  LayoutDashboard,
  MessageCircle,
  Network,
  Send,
  ShieldCheck,
  Sparkles,
  GitBranch,
  Search,
  CheckCircle2,
  Menu
} from 'lucide-react';

const demoMetrics = [
  ['534', 'Source chunks', 'Current source dataset'],
  ['22,292', 'Candidate mentions', 'Detected by SciSpaCy'],
  ['4,810', 'Accepted mentions', 'Passed configured filters'],
  ['810', 'Unique entities', 'Extracted ontology entities']
];

const WELCOME_MESSAGE =
  'Welcome to MedGraph AI! Ask a medical question to explore answers and their supporting source documents.';

function getConceptName(concept) {
  if (typeof concept === 'string') return concept;

  return (
    concept?.name ||
    concept?.target_name ||
    concept?.label ||
    concept?.canonical_name ||
    concept?.entity ||
    concept?.concept ||
    'Unknown concept'
  );
}

function formatScore(score) {
  const number = Number(score);
  return Number.isFinite(number) ? number.toFixed(3) : 'N/A';
}
// -----------------------------------------
// EVIDENCE-GROUNDED REASONING ASSESSMENT
// -----------------------------------------

function MessageReasoning({ reasoning, available, sources = [] }) {
  if (!reasoning || typeof reasoning !== 'object') {
    return null;
  }

  const supportingFindings = Array.isArray(
    reasoning.supporting_findings
  )
    ? reasoning.supporting_findings
    : [];

  const conflictingFindings = Array.isArray(
    reasoning.conflicting_findings
  )
    ? reasoning.conflicting_findings
    : [];

  const evidenceGaps = Array.isArray(reasoning.evidence_gaps)
    ? reasoning.evidence_gaps
    : [];

  const graphAssessment = Array.isArray(reasoning.graph_assessment)
    ? reasoning.graph_assessment
    : [];

  const quality = [
    'SUFFICIENT',
    'PARTIAL',
    'INSUFFICIENT'
  ].includes(reasoning.evidence_quality)
    ? reasoning.evidence_quality
    : 'UNKNOWN';

  const qualityClass = quality.toLowerCase();

  const formatStatus = status =>
    String(status || 'NOT_ESTABLISHED')
      .replaceAll('_', ' ');

  return (
    <section className="reasoning-panel">
      <details>
        <summary className="reasoning-summary">
          <span className="reasoning-heading">
            Evidence reasoning
          </span>

          <span className={`evidence-quality ${qualityClass}`}>
            {quality === 'SUFFICIENT' ? 'SUPPORTED' : quality}
          </span>
        </summary>

        {!available && (
          <p className="reasoning-unavailable">
            Structured reasoning could not be generated for this
            response. Review the retrieved source passages directly.
          </p>
        )}

        {reasoning.question_interpretation && (
          <div className="reasoning-block">
            <h4>Question interpretation</h4>
            <p>{reasoning.question_interpretation}</p>
          </div>
        )}

        {supportingFindings.length > 0 && (
          <div className="reasoning-block">
            <h4>
              Supporting findings ({supportingFindings.length})
            </h4>

            {supportingFindings.map((item, index) => (
              <article
                className="reasoning-item supporting"
                key={`support-${index}`}
              >
                <strong>{item.finding || 'Finding'}</strong>

                {item.explanation && (
                  <p>{item.explanation}</p>
                )}

                {Array.isArray(item.source_chunk_ids) &&
  item.source_chunk_ids.length > 0 && (
    <div className="finding-sources">
      <strong>Supporting passages:</strong>
      {sources.map((source, sourceIndex) => {
        const chunkId = String(source?.chunk_id ?? '');

        if (!item.source_chunk_ids.map(String).includes(chunkId)) {
          return null;
        }

        const sourceId =
          `source-card-${sourceIndex}-${chunkId.replace(
            /[^a-zA-Z0-9_-]/g,
            '-'
          )}`;

        return (
          <a
            key={sourceId}
            href={`#${sourceId}`}
            className="finding-source-link"
          >
            {source?.title || source?.source || 'Medical document'}
            {' · Chunk '}
            {chunkId}
          </a>
        );
      })}
    </div>
  )}
              </article>
            ))}
          </div>
        )}

        {conflictingFindings.length > 0 && (
          <div className="reasoning-block">
            <h4>
              Conflicting findings ({conflictingFindings.length})
            </h4>

            {conflictingFindings.map((item, index) => (
              <article
                className="reasoning-item conflicting"
                key={`conflict-${index}`}
              >
                <strong>{item.issue || 'Evidence conflict'}</strong>

                {item.explanation && (
                  <p>{item.explanation}</p>
                )}

                {Array.isArray(item.source_chunk_ids) &&
                  item.source_chunk_ids.length > 0 && (
                    <small>
                      Source chunks: {item.source_chunk_ids.join(', ')}
                    </small>
                  )}
              </article>
            ))}
          </div>
        )}

        {evidenceGaps.length > 0 && (
          <div className="reasoning-block">
            <h4>Evidence gaps ({evidenceGaps.length})</h4>

            <ul>
              {evidenceGaps.map((gap, index) => (
                <li key={`gap-${index}`}>
                  {typeof gap === 'string'
                    ? gap
                    : JSON.stringify(gap)}
                </li>
              ))}
            </ul>
          </div>
        )}

        {graphAssessment.length > 0 && (
          <div className="reasoning-block">
            <h4>Knowledge graph assessment</h4>

            {graphAssessment.map((item, index) => (
              <article
                className="reasoning-item graph-assessment"
                key={`graph-${index}`}
              >
                <strong>
                  {item.relationship || 'Relationship'}
                </strong>

                <span className="graph-assessment-status">
                  {formatStatus(item.status)}
                </span>

                {item.explanation && (
                  <p>{item.explanation}</p>
                )}
              </article>
            ))}
          </div>
        )}

        {reasoning.reasoning_summary && (
          <div className="reasoning-block reasoning-conclusion">
            <h4>Evidence assessment summary</h4>
            <p>{reasoning.reasoning_summary}</p>
          </div>
        )}

        <p className="reasoning-disclaimer">
          This is an AI-generated assessment of retrieved evidence,
          not a diagnosis or independently validated clinical conclusion.
        </p>
      </details>
    </section>
  );
}
// --------------------------------------------------
// SOURCE PASSAGES
// --------------------------------------------------

function MessageSources({ sources }) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return null;
  }

  return (
    <div className="answer-sources">
      <h4>Sources used ({sources.length})</h4>

      {sources.map((source, index) => (
        <details
  open
  id={`source-card-${index}-${String(
    source?.chunk_id ?? 'na'
  ).replace(/[^a-zA-Z0-9_-]/g, '-')}`}
  className="source-card"
  key={`${source?.chunk_id ?? index}-${index}`}
>
          <summary>
            {source?.title ||
              source?.document ||
              source?.source ||
              'Medical document'}
            {' — Chunk '}
            {source?.chunk_id ?? 'N/A'}
          </summary>

          <div className="source-content">
            {source?.document && (
              <p>
                <strong>Document:</strong> {source.document}
              </p>
            )}

            {source?.source && (
              <p>
                <strong>Source:</strong> {source.source}
              </p>
            )}

            <p className="source-text">
              {source?.text || 'No passage text available.'}
            </p>

            {source?.score != null &&
              Number.isFinite(Number(source.score)) && (
                <small>
                  Similarity score: {Number(source.score).toFixed(4)}
                </small>
              )}

            {Array.isArray(source?.concepts) &&
              source.concepts.length > 0 && (
                <p className="source-concepts">
                  <strong>Related concepts:</strong>{' '}
                  {source.concepts.map(getConceptName).join(', ')}
                </p>
              )}
          </div>
        </details>
      ))}
    </div>
  );
}

// --------------------------------------------------
// GENERATED MEDICAL IMAGES
// --------------------------------------------------

function MessageImages({ images }) {
  if (!Array.isArray(images) || images.length === 0) {
    return null;
  }

  return (
    <div className="generated-images">
      <h4>Medical Illustrations</h4>

      <div className="generated-image-grid">
        {images.map((image, index) => {
          const imageUrl =
            typeof image === 'string'
              ? image
              : image?.image_url || image?.url;

          if (!imageUrl) return null;

          const description =
            typeof image === 'object' && image !== null
              ? image.description || 'Educational medical illustration'
              : 'Educational medical illustration';

          return (
            <figure key={`${imageUrl}-${index}`}>
              <img
                src={imageUrl}
                alt={description}
                loading="lazy"
                onError={event => {
                  console.error(
                    'Unable to load generated image:',
                    imageUrl
                  );
                  event.currentTarget.style.display = 'none';
                }}
              />

              <figcaption>{description}</figcaption>
            </figure>
          );
        })}
      </div>
    </div>
  );
}

// --------------------------------------------------
// RETRIEVED CONCEPTS
// --------------------------------------------------

function MessageConcepts({ concepts }) {
  if (!Array.isArray(concepts) || concepts.length === 0) {
    return null;
  }

  return (
    <div className="source-concepts">
      <strong>Retrieved concepts:</strong>{' '}

      {concepts.map((concept, index) => (
        <span key={concept?.id || index}>
          {getConceptName(concept)}
          {index < concepts.length - 1 ? ', ' : ''}
        </span>
      ))}
    </div>
  );
}

// --------------------------------------------------
// DOCUMENT GRAPH RELATIONSHIPS
// --------------------------------------------------

function MessageGraphFacts({ facts, count }) {
  if (!Array.isArray(facts) || facts.length === 0) {
    return null;
  }

  return (
    <section className="source-concepts graph-facts">
      <h3>
        Document Graph Relationships ({count ?? facts.length})
      </h3>

      <p className="graph-note">
        Relationships extracted from retrieved document chunks.
        These are document-to-concept links, not necessarily
        clinical or causal relationships.
      </p>

      {facts.map((fact, index) => (
        <article
          className="graph-fact"
          key={`${fact.source_chunk || 'chunk'}-${fact.concept_id || fact.concept || 'concept'}-${index}`}
        >
          <h4>
            {index + 1}. {fact.concept || 'Medical concept'}
          </h4>

          <p>
            <strong>Relationship type:</strong>{' '}
            {fact.relationship || 'MENTIONS'}
          </p>

          {fact.mention && (
            <p>
              <strong>Extracted mention:</strong> {fact.mention}
            </p>
          )}

          {fact.document && (
            <p>
              <strong>Document:</strong> {fact.document}
            </p>
          )}

          {fact.source && (
            <p>
              <strong>Source:</strong> {fact.source}
            </p>
          )}

          {fact.chunk_id != null && (
            <p>
              <strong>Chunk ID:</strong> {fact.chunk_id}
            </p>
          )}

          {fact.source_chunk && (
            <p>
              <strong>Graph node ID:</strong> {fact.source_chunk}
            </p>
          )}

          {fact.evidence_text && (
            <div className="graph-evidence">
              <strong>Original supporting passage:</strong>
              <p className="source-text">
                {fact.evidence_text}
              </p>
            </div>
          )}

          {fact.context && (
            <p>
              <strong>Extracted mention context:</strong>{' '}
              {fact.context}
            </p>
          )}

          <div className="graph-fact-scores">
            <p>
              <strong>Relevance score:</strong>{' '}
              {formatScore(fact.final_score)}
            </p>

            <p>
              <strong>Evidence linked:</strong>{' '}
              {fact.evidence_linked ? 'Yes' : 'No'}
            </p>
          </div>
        </article>
      ))}
    </section>
  );
}

// --------------------------------------------------
// NEO4J CLINICAL RELATIONSHIP CANDIDATES
// --------------------------------------------------

function MessageClinicalRelationships({ relationships, count }) {
  if (!Array.isArray(relationships) || relationships.length === 0) {
    return null;
  }

  return (
    <section className="clinical-relationships">
      <h3>
        Clinical Relationship Candidates ({count ?? relationships.length})
      </h3>

      <p className="graph-note">
        Automatically retrieved relationship candidates.
        These are not confirmed medical facts and require
        medical validation.
      </p>

      {relationships.map((fact, index) => (
        <article
          className="graph-fact"
          key={`${fact.source_id}-${fact.relationship}-${fact.target_id}-${index}`}
        >
          <h4>
            {fact.source || fact.source_id || 'Unknown concept'}
            {' → '}
            {fact.relationship || 'RELATED_TO'}
            {' → '}
            {fact.target || fact.target_id || 'Unknown concept'}
          </h4>

          {fact.evidence && (
            <p>
              <strong>Evidence:</strong> {fact.evidence}
            </p>
          )}

          {fact.evidence_phrase && (
            <p>
              <strong>Evidence phrase:</strong> {fact.evidence_phrase}
            </p>
          )}

          {fact.evidence_document && (
            <p>
              <strong>Document:</strong> {fact.evidence_document}
            </p>
          )}

          {fact.evidence_chunk_id != null && (
            <p>
              <strong>Evidence chunk:</strong> {fact.evidence_chunk_id}
            </p>
          )}

          <p>
            <strong>Relevance score:</strong>{' '}
            {formatScore(fact.relevance_score)}
          </p>

          <p>
            <strong>Validation status:</strong>{' '}
            {fact.validation_status || 'UNVALIDATED'}
          </p>

          <p>
            <strong>Candidate status:</strong>{' '}
            {fact.candidate_status || 'REQUIRES MEDICAL VALIDATION'}
          </p>
        </article>
      ))}
    </section>
  );
}

// --------------------------------------------------
// SPARQL GRAPH EVIDENCE
// --------------------------------------------------

function MessageSparqlRelationships({ relationships, count }) {
  if (!Array.isArray(relationships) || relationships.length === 0) {
    return null;
  }

  return (
    <section className="clinical-relationships">
      <h3>
        SPARQL Graph Evidence ({count ?? relationships.length})
      </h3>

      <p className="graph-note">
        Evidence-backed relationships retrieved through RDF/SPARQL
        queries. These are graph-derived candidates, not confirmed
        medical facts, and require medical validation.
      </p>

      {relationships.map((fact, index) => (
        <article
          className="graph-fact"
          key={`${fact.source}-${fact.relationship}-${fact.target}-${fact.evidence_chunk_id ?? index}`}
        >
          <h4>
            {fact.source || 'Unknown concept'}
            {' → '}
            {fact.relationship || 'RELATED_TO'}
            {' → '}
            {fact.target || 'Unknown concept'}
          </h4>

          {fact.evidence && (
            <p>
              <strong>Evidence:</strong> {fact.evidence}
            </p>
          )}

          {fact.evidence_phrase && (
            <p>
              <strong>Evidence phrase:</strong> {fact.evidence_phrase}
            </p>
          )}

          {fact.evidence_document && (
            <p>
              <strong>Document:</strong> {fact.evidence_document}
            </p>
          )}

          {fact.evidence_chunk_id != null && (
            <p>
              <strong>Evidence chunk:</strong> {fact.evidence_chunk_id}
            </p>
          )}

          <p>
            <strong>Validation status:</strong>{' '}
            {fact.validation_status || 'UNVALIDATED'}
          </p>

          <p>
            <strong>Candidate status:</strong>{' '}
            {fact.candidate_status || 'REQUIRES MEDICAL VALIDATION'}
          </p>
        </article>
      ))}
    </section>
  );
}

// --------------------------------------------------
// KNOWLEDGE GRAPH VISUALIZATION
// --------------------------------------------------

function MessageGraphVisualization({ graph }) {
  const [selectedNode, setSelectedNode] = useState(null);

  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const edges = Array.isArray(graph?.edges) ? graph.edges : [];

  if (nodes.length === 0 || edges.length === 0) {
    return (
      <div className="graph-empty">
        No graph visualization data available.
        Check the backend graph response.
      </div>
    );
  }

  const documentNodes = nodes.filter(
    node => node.node_type === 'DocumentChunk'
  );

  const conceptNodes = nodes.filter(
    node => node.node_type === 'MedicalConcept'
  );

  const positions = {};

  documentNodes.forEach((node, index) => {
    positions[node.id] = {
      x: 20,
      y: 30 + index * 90,
      width: 220,
      height: 60
    };
  });

  conceptNodes.forEach((node, index) => {
    positions[node.id] = {
      x: 520,
      y: 30 + index * 90,
      width: 220,
      height: 60
    };
  });

  const graphHeight =
    Math.max(documentNodes.length, conceptNodes.length, 1) * 90 + 50;

  return (
    <section className="graph-visualization">
      <div className="graph-heading">
        <div>
          <h4>Knowledge Graph Visualization</h4>
          <small>
            {nodes.length} nodes · {edges.length} relationships
          </small>
        </div>
      </div>

      <div className="graph-legend">
        <span>
          <i className="legend-document" />
          Document chunks
        </span>

        <span>
          <i className="legend-concept" />
          Medical concepts
        </span>
      </div>

      <div className="graph-canvas">
        <svg
          viewBox={`0 0 760 ${graphHeight}`}
          role="img"
          aria-label="Document chunks connected to medical concepts"
        >
          {edges.map((edge, index) => {
            const source = positions[edge.source];
            const target = positions[edge.target];

            if (!source || !target) return null;

            const x1 = source.x + source.width;
            const y1 = source.y + source.height / 2;
            const x2 = target.x;
            const y2 = target.y + target.height / 2;
            const middleX = (x1 + x2) / 2;

            return (
              <g key={edge.id || index}>
                <path
                  d={`
                    M ${x1} ${y1}
                    C ${middleX} ${y1},
                      ${middleX} ${y2},
                      ${x2} ${y2}
                  `}
                  className="graph-edge"
                >
                  <title>
                    {edge.label || 'MENTIONS'}
                    {edge.mention_text ? `: ${edge.mention_text}` : ''}
                    {` | Relevance: ${formatScore(edge.final_score)}`}
                  </title>
                </path>
              </g>
            );
          })}

          {nodes.map(node => {
            const position = positions[node.id];

            if (!position) return null;

            const isDocument = node.node_type === 'DocumentChunk';
            const label = node.label || node.id;

            const displayLabel =
              label.length > 27 ? `${label.slice(0, 27)}...` : label;

            return (
              <g
                key={node.id}
                className="graph-node"
                role="button"
                tabIndex={0}
                aria-label={`Select ${label}`}
                onClick={() => setSelectedNode(node)}
                onKeyDown={event => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    setSelectedNode(node);
                  }
                }}
              >
                <rect
                  x={position.x}
                  y={position.y}
                  width={position.width}
                  height={position.height}
                  rx="10"
                  className={
                    isDocument
                      ? 'graph-document-node'
                      : 'graph-concept-node'
                  }
                />

                <text
                  x={position.x + 12}
                  y={position.y + 23}
                  className="graph-node-type"
                >
                  {isDocument ? 'DOCUMENT CHUNK' : 'MEDICAL CONCEPT'}
                </text>

                <text
                  x={position.x + 12}
                  y={position.y + 44}
                  className="graph-node-label"
                >
                  {displayLabel}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {selectedNode && (
        <div className="graph-node-details">
          <button
            type="button"
            onClick={() => setSelectedNode(null)}
            aria-label="Close node details"
          >
            ×
          </button>

          <h4>{selectedNode.label || selectedNode.id}</h4>

          <p>
            <strong>Node type:</strong> {selectedNode.node_type}
          </p>

          <p>
            <strong>Node ID:</strong> {selectedNode.id}
          </p>

          {selectedNode.document && (
            <p>
              <strong>Document:</strong> {selectedNode.document}
            </p>
          )}

          {selectedNode.source && (
            <p>
              <strong>Source:</strong> {selectedNode.source}
            </p>
          )}

          {selectedNode.chunk_id != null && (
            <p>
              <strong>Chunk:</strong> {selectedNode.chunk_id}
            </p>
          )}

          {selectedNode.semantic_type && (
            <p>
              <strong>Semantic type:</strong>{' '}
              {Array.isArray(selectedNode.semantic_type)
                ? selectedNode.semantic_type.join(', ')
                : selectedNode.semantic_type}
            </p>
          )}
        </div>
      )}

      <p className="graph-note">
        Document-to-concept connections represent MENTIONS relationships.
        Concept-to-concept connections represent unvalidated clinical
        relationship candidates. Graph relevance scores do not establish
        medical correctness.
      </p>
    </section>
  );
}

// --------------------------------------------------
// MAIN APPLICATION
// --------------------------------------------------

export default function App() {
  const [health, setHealth] = useState('Checking');
  const [page, setPage] = useState('Overview');
  const [entities, setEntities] = useState([]);
  const [relationships, setRelationships] = useState([]);
  const [term, setTerm] = useState('');
  const [q, setQ] = useState('');
  const [busy, setBusy] = useState(false);
    // ------------------------------------------------
  // INDEPENDENT GRAPH REASONING STATE
  // ------------------------------------------------

  const [graphSelectedEntity, setGraphSelectedEntity] = useState(null);

  const [graphRelationships, setGraphRelationships] = useState({
    incoming_relationships: [],
    outgoing_relationships: []
  });

  const [graphPaths, setGraphPaths] = useState([]);
  const [graphCandidates, setGraphCandidates] = useState([]);
  const [graphStats, setGraphStats] = useState(null);
  const [graphEntities, setGraphEntities] = useState([]);
  const [graphMaxHops, setGraphMaxHops] = useState(3);
  const [graphBusy, setGraphBusy] = useState(false);
  const [graphError, setGraphError] = useState('');
  const [graphResponseTime, setGraphResponseTime] = useState(null);
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      text: WELCOME_MESSAGE,
      sources: [],
      concepts: [],
      rankedGraphFacts: [],
      documentGraphRelationships: [],
      documentGraphRelationshipCount: 0,
      clinicalRelationships: [],
      clinicalRelationshipCount: 0,
      graphVisualization: { nodes: [], edges: [] },
      images: []
    }
  ]);


  // ------------------------------------------------
  // INITIAL API CONNECTION
  // ------------------------------------------------

  useEffect(() => {
    fetch('/api/health')
      .then(async response => {
        if (!response.ok) {
          throw new Error('Health request failed');
        }
        return response.json();
      })
      .then(data => {
        setHealth(data.status === 'ok' ? 'Connected' : 'Check API');
      })
      .catch(() => setHealth('Offline'));

        // Load medical entities
    fetch('/api/entities?limit=200')
      .then(async response => {
        if (!response.ok) {
          throw new Error('Entity request failed');
        }
        return response.json();
      })
      .then(data => {
        setEntities(
          Array.isArray(data.entities) ? data.entities : []
        );
      })
      .catch(() => setEntities([]));

    // Load medical relationships
    fetch('/api/relationships?limit=200')
      .then(async response => {
        if (!response.ok) {
          throw new Error('Relationship request failed');
        }
        return response.json();
      })
      .then(data => {
        setRelationships(
          Array.isArray(data.relationships) ? data.relationships : []
        );
      })
      .catch(() => setRelationships([]));
  }, []);
    // ------------------------------------------------
  // INDEPENDENT GRAPH REASONING API HANDLERS
  // ------------------------------------------------



  async function exploreGraphEntity(entity) {
  if (!entity?.id) return;

  setGraphSelectedEntity(entity);
  setGraphRelationships({
    incoming_relationships: [],
    outgoing_relationships: []
  });
  setGraphPaths([]);
  setGraphCandidates([]);
  setGraphError('');
  setGraphResponseTime(null);
  setGraphBusy(true);

  const startTime = performance.now();

  try {
    const encodedEntity = encodeURIComponent(entity.id);

    const [relationshipResponse, pathResponse] = await Promise.all([
      fetch(
        `/api/graph-reasoning/relationships?entity=${encodedEntity}`
      ),
      fetch(
        `/api/graph-reasoning/paths?entity=${encodedEntity}&max_hops=${graphMaxHops}&max_paths=100`
      )
    ]);

    const relationshipData = await relationshipResponse.json();
    const pathData = await pathResponse.json();

    if (!relationshipResponse.ok) {
      throw new Error(
        relationshipData.detail || 'Relationship exploration failed.'
      );
    }

    if (!pathResponse.ok) {
      throw new Error(
        pathData.detail || 'Multi-hop exploration failed.'
      );
    }

    setGraphRelationships(relationshipData);

    setGraphPaths(
      Array.isArray(pathData.paths) ? pathData.paths : []
    );

    setGraphCandidates(
      Array.isArray(pathData.candidate_insights)
        ? pathData.candidate_insights
        : []
    );

    setGraphResponseTime(
      Number((performance.now() - startTime).toFixed(2))
    );

  } catch (error) {
    setGraphError(error.message);
  } finally {
    setGraphBusy(false);
  }
}
  async function loadGraphStats() {
    try {
      const response = await fetch('/api/graph-reasoning/stats');

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Graph statistics unavailable.');
      }

      setGraphStats(data);
    } catch (error) {
      setGraphError(error.message);
    }
  }
  async function loadGraphEntities() {
  try {
    const response = await fetch('/api/graph-reasoning/entities');
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || 'Unable to load graph entities.');
    }

    setGraphEntities(
      Array.isArray(data.entities) ? data.entities : []
    );
  } catch (error) {
    setGraphError(error.message);
  }
}
  // ------------------------------------------------
  // ASK QUESTION
  // ------------------------------------------------

  async function ask(text = q) {
    const question = text.trim();

    if (!question || busy) return;

    setMessages(current => [
      ...current,
      {
        role: 'user',
        text: question
      }
    ]);

    setQ('');
    setBusy(true);

    try {
      const response = await fetch('/api/ask', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json'
        },
        body: JSON.stringify({ question })
      });

      const raw = await response.text();

      if (!raw.trim()) {
        throw new Error(
          `The backend returned an empty response (HTTP ${response.status}). Check the FastAPI terminal.`
        );
      }

      let data;

      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(
          `The backend returned invalid JSON (HTTP ${response.status}): ${raw.slice(0, 250)}`
        );
      }

      if (!response.ok) {
        throw new Error(
          data.detail || `Request failed (HTTP ${response.status}).`
        );
      }

      // Support standard FastAPI and wrapped responses.
      const payload =
        data?.data && typeof data.data === 'object'
          ? data.data
          : data?.result && typeof data.result === 'object'
            ? data.result
            : data?.response &&
                typeof data.response === 'object'
              ? data.response
              : data;

      // Retrieved source passages.
      const sources = Array.isArray(payload?.sources)
        ? payload.sources
        : Array.isArray(data?.sources)
          ? data.sources
          : [];

      // Retrieved medical concepts.
      const concepts = Array.isArray(payload?.concepts)
        ? payload.concepts
        : Array.isArray(data?.concepts)
          ? data.concepts
          : [];

      // Ranked document graph facts.
      const rankedGraphFacts = Array.isArray(
        payload?.ranked_graph_facts
      )
        ? payload.ranked_graph_facts
        : Array.isArray(data?.ranked_graph_facts)
          ? data.ranked_graph_facts
          : [];

      // Evidence-linked document graph relationships.
      const documentGraphRelationships = Array.isArray(
        payload?.document_graph_relationships
      )
        ? payload.document_graph_relationships
        : Array.isArray(data?.document_graph_relationships)
          ? data.document_graph_relationships
          : rankedGraphFacts;

      const documentGraphRelationshipCount =
        payload?.document_graph_relationship_count ??
        data?.document_graph_relationship_count ??
        documentGraphRelationships.length;

      // IMPORTANT: These declarations were missing in your file.
      // They must appear before the setMessages call below.
      const clinicalRelationships = Array.isArray(
        payload?.clinical_relationships
      )
        ? payload.clinical_relationships
        : Array.isArray(data?.clinical_relationships)
          ? data.clinical_relationships
          : [];

      const clinicalRelationshipCount =
        payload?.clinical_relationship_count ??
        data?.clinical_relationship_count ??
        clinicalRelationships.length;
      
      // SPARQL graph relationship candidates.
      const sparqlRelationships = Array.isArray(
        payload?.sparql_relationships
      )
        ? payload.sparql_relationships
        : Array.isArray(data?.sparql_relationships)
          ? data.sparql_relationships
          : [];

      const sparqlRelationshipCount =
        payload?.sparql_relationship_count ??
        data?.sparql_relationship_count ??
        sparqlRelationships.length;

      // Graph visualization.
      const graphVisualization =
        payload?.graph_visualization ||
        data?.graph_visualization ||
        {
          nodes: [],
          edges: []
        };

      // Generated medical images.
      const images = Array.isArray(payload?.images)
        ? payload.images
        : Array.isArray(data?.images)
          ? data.images
          : [];

      // AI answer.
      const answer =
        payload?.answer ||
        data?.answer ||
        (typeof data?.response === 'string' ? data.response : '') ||
        'No answer returned.';
      // Evidence-grounded reasoning assessment.
      const reasoning =
        payload?.reasoning ||
        data?.reasoning ||
        null;

      const reasoningAvailable =
        payload?.reasoning_available ??
        data?.reasoning_available ??
        false;
      // Save the complete backend response.
      setMessages(current => [
        ...current,
        {
          role: 'assistant',
          text: answer,
          warning: payload?.warning || data?.warning || '',
          sources,
          concepts,
          reasoning,
          reasoningAvailable,
          rankedGraphFacts,
          documentGraphRelationships,
          documentGraphRelationshipCount,
          clinicalRelationships,
          clinicalRelationshipCount,
          sparqlRelationships,
          sparqlRelationshipCount,
          graphVisualization,


          graphNodeCount:
            payload?.graph_node_count ??
            data?.graph_node_count ??
            graphVisualization.nodes.length,

          graphEdgeCount:
            payload?.graph_edge_count ??
            data?.graph_edge_count ??
            graphVisualization.edges.length,

          graphFactsCount:
            payload?.graph_facts_count ??
            data?.graph_facts_count ??
            rankedGraphFacts.length,

          rankedGraphFactsCount:
            payload?.ranked_graph_facts_count ??
            data?.ranked_graph_facts_count ??
            rankedGraphFacts.length,

          images,
          imageJobId: payload?.image_job_id || data?.image_job_id || '',
          model: payload?.model || data?.model || '',

          retrievedCount:
            payload?.retrieved_count ??
            data?.retrieved_count ??
            sources.length,

                    responseKeys: Object.keys(data || {})
        }
      ]);

      // ------------------------------------------------
      // BACKGROUND MEDICAL IMAGE GENERATION
      // ------------------------------------------------

      const imageJobId =
        payload?.image_job_id || data?.image_job_id;

      if (imageJobId) {
        const pollImages = async () => {
          const maxAttempts = 90;

          for (let attempt = 0; attempt < maxAttempts; attempt++) {
            await new Promise(resolve =>
              setTimeout(resolve, 2000)
            );

            try {
              const imageResponse = await fetch(
                `/api/images/${imageJobId}`
              );

              if (!imageResponse.ok) {
                continue;
              }

              const imageData = await imageResponse.json();

              if (imageData.status === 'completed') {
                setMessages(current =>
                  current.map(message =>
                    message.role === 'assistant' &&
                    message.imageJobId === imageJobId
                      ? {
                          ...message,
                          images: Array.isArray(imageData.images)
                            ? imageData.images
                            : []
                        }
                      : message
                  )
                );

                return;
              }

              if (imageData.status === 'failed') {
                console.error('Medical image generation failed.');
                return;
              }
            } catch (imageError) {
              console.error('Image polling error:', imageError);
            }
          }

          console.warn('Medical image generation timed out.');
        };

        pollImages();
      }

    } catch (error) {
      console.error('MedGraph API request failed:', error);

      setMessages(current => [
        ...current,
        {
          role: 'assistant',
          text: error.message || 'Unable to contact the backend.',
          warning: 'Backend request failed.',
          sources: [],
          concepts: [],
          rankedGraphFacts: [],
          documentGraphRelationships: [],
          documentGraphRelationshipCount: 0,
          clinicalRelationships: [],
          clinicalRelationshipCount: 0,
          graphVisualization: { nodes: [], edges: [] },
          images: [],
          isError: true
        }
      ]);
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------
  // ENTITY SEARCH
  // ------------------------------------------------

    // ------------------------------------------------
  // RELATIONSHIP SEARCH
  // ------------------------------------------------
    // ------------------------------------------------
  // ENTITY SEARCH
  // ------------------------------------------------

  const name = entity =>
    typeof entity === 'string'
      ? entity
      : entity?.name ||
        entity?.label ||
        entity?.canonical_name ||
        entity?.entity ||
        'Medical entity';

  const filteredEntities = entities.filter(entity =>
    name(entity).toLowerCase().includes(term.toLowerCase())
  );
  const filteredRelationships = relationships.filter(item => {
    const searchable = [
      item.source_name,
      item.relation,
      item.target_name,
      item.validation_status
    ].join(' ').toLowerCase();

    return searchable.includes(term.toLowerCase());
  });

  // ------------------------------------------------
  // APPLICATION UI
  // ------------------------------------------------

  return (
    <div className="layout">
      <aside className="side">
        <div className="logo">
          <span>
            <HeartPulse />
          </span>

          <div>
            <b>MedGraph AI</b>
            <small>Medical Graph RAG</small>
          </div>
        </div>

        <p className="label">WORKSPACE</p>

        {[
          ['Overview', LayoutDashboard],
          ['Medical AI Chat', MessageCircle],
          ['Entity Explorer', Network],
          ['Graph Reasoning', Sparkles],
          ['Relationship Explorer', GitBranch],
          ['Pipeline & Tools', GitBranch]
        ].map(([label, Icon]) => (
          <button
            className={`nav ${page === label ? 'active' : ''}`}
            onClick={() => {
  setPage(label);

  if (label === 'Graph Reasoning') {
    loadGraphStats();
    loadGraphEntities();
  }
}}
            key={label}
          >
            <Icon size={18} />
            {label}
          </button>
        ))}

        <div className="sidebottom">
          <ShieldCheck size={18} />

          <span>
            <b>Privacy first</b>
            <small>Demo only. Avoid patient identifiers.</small>
          </span>
        </div>
      </aside>

      <main>
        <header>
          <button
            className="mobile"
            aria-label="Toggle navigation"
            onClick={() =>
              document.querySelector('.side')?.classList.toggle('open')
            }
          >
            <Menu />
          </button>

          <span>
            Workspace / <b>{page}</b>
          </span>

          <div className="pill">
            <i className={health === 'Connected' ? 'green' : ''} />
            {health}
          </div>
        </header>

        <div className="content">
          {/* OVERVIEW PAGE */}
          {page === 'Overview' && (
            <>
              <section className="hero">
                <div className="eyebrow">
                  <Sparkles size={14} />
                  MEDICAL KNOWLEDGE INTELLIGENCE
                </div>

                <h1>
                  Medical insights,
                  <br />
                  <span>connected by knowledge.</span>
                </h1>

                <p>
                  Explore extracted medical entities, inspect your knowledge
                  graph, and test retrieval-augmented answers.
                </p>

                <button
                  className="primary"
                  onClick={() => setPage('Medical AI Chat')}
                >
                  <MessageCircle size={17} />
                  Try Medical AI Chat
                </button>

                <div className="heroicon">
                  <HeartPulse size={76} />
                  <span />
                  <span />
                </div>
              </section>

              <div className="sectiontitle">
                <div>
                  <h2>Pipeline at a glance</h2>
                  <p>Current reported extraction results</p>
                </div>

                <span className="tag">
                  <Activity size={14} />
                  Project metrics
                </span>
              </div>

              <div className="metrics">
                {demoMetrics.map(([value, label, description], index) => {
                  const Icon = [
                    FileSearch,
                    Search,
                    CheckCircle2,
                    Network
                  ][index];

                  return (
                    <article className="metric" key={label}>
                      <span className={`mi m${index}`}>
                        <Icon size={19} />
                      </span>

                      <small>{label}</small>
                      <strong>{value}</strong>
                      <p>{description}</p>
                    </article>
                  );
                })}
              </div>

              <div className="twocol">
                <section className="panel">
                  <h2>Knowledge pipeline</h2>
                  <p>From medical text to contextual answers</p>

                  {[
                    ['01', 'Medical text chunks', 'Input data'],
                    ['02', 'SciSpaCy + UMLS', 'Entity extraction and linking'],
                    ['03', 'Validation + ontology', 'Filter and classify concepts'],
                    ['04', 'Medical knowledge graph', 'Nodes and relationships'],
                    ['05', 'Graph retrieval + LLM', 'Context-aware response']
                  ].map(([number, title, description]) => (
                    <div className="step" key={number}>
                      <span>{number}</span>

                      <div>
                        <b>{title}</b>
                        <small>{description}</small>
                      </div>
                    </div>
                  ))}
                </section>

                <section className="panel">
                  <h2>System status</h2>
                  <p>Local service connection</p>

                  <div className="service">
                    <Database />

                    <div>
                      <b>FastAPI backend</b>
                      <small>127.0.0.1:8000</small>
                    </div>

                    <strong>{health}</strong>
                  </div>

                  <div className="service">
                    <Bot />

                    <div>
                      <b>Graph + Ollama</b>
                      <small>Requires adapter verification</small>
                    </div>

                    <strong>Verify</strong>
                  </div>

                  <div className="note">
                    Metrics are extraction counts, not medical answer accuracy.
                  </div>
                </section>
              </div>
            </>
          )}

          {/* MEDICAL AI CHAT PAGE */}
          {page === 'Medical AI Chat' && (
            <>
              <div className="title">
                <h1>Medical AI Chat</h1>

                <p>
                  Test your graph retrieval and language-model workflow.
                </p>
              </div>

              <section className="panel chat">
                <div className="chathead">
                  <HeartPulse />

                  <div>
                    <b>MedGraph Assistant</b>
                    <small>Context-aware demo · Not for diagnosis</small>
                  </div>
                </div>

                <div className="msgs">
                  {messages.map((message, index) => (
                    <div
                      className={`msg ${message.role}`}
                      key={`${message.role}-${index}`}
                    >
                      <b>
                        {message.role === 'user' ? 'You' : 'MedGraph AI'}
                      </b>

                      <p>{message.text}</p>

                      {message.role === 'assistant' && (
                        <MessageImages images={message.images} />
                      )}

                      {message.warning && (
                        <small className="warn">
                          {message.warning}
                        </small>
                      )}

                      {message.role === 'assistant' && (
                        <>
                          {message.model && (
                            <small className="disclaimer">
                              Model: {message.model}
                              {message.retrievedCount > 0
                                ? ` · Passages retrieved: ${message.retrievedCount}`
                                : ''}
                            </small>
                          )}
                          <MessageReasoning
  reasoning={message.reasoning}
  available={message.reasoningAvailable}
  sources={message.sources}
/>
                          <MessageSources sources={message.sources} />

                          <MessageConcepts concepts={message.concepts} />

                        

                          <MessageClinicalRelationships
                            relationships={message.clinicalRelationships}
                            count={message.clinicalRelationshipCount}
                          />
                          <MessageSparqlRelationships
                            relationships={message.sparqlRelationships}
                            count={message.sparqlRelationshipCount}
                          />
                          {message.text !== WELCOME_MESSAGE && (
                            <MessageGraphVisualization
                              graph={message.graphVisualization}
                            />
                          )}

                          {message.text !== WELCOME_MESSAGE &&
                            (!message.sources ||
                              message.sources.length === 0) && (
                              <small className="warn">
                                No source passages were found in the frontend
                                response.
                                {message.responseKeys?.length
                                  ? ` Response fields: ${message.responseKeys.join(', ')}.`
                                  : ' Check the /api/ask response and Vite proxy.'}
                              </small>
                            )}
                        </>
                      )}
                    </div>
                  ))}

                  {busy && (
                    <p>Retrieving context and generating answer…</p>
                  )}
                </div>

                <div className="samples">
                  {[
                    'What are the common symptoms of dengue fever?',
                    'What are the warning signs of severe dengue?',
                    'How long does the febrile phase of dengue last?'
                  ].map(sample => (
                    <button
                      onClick={() => ask(sample)}
                      disabled={busy}
                      key={sample}
                    >
                      {sample}
                    </button>
                  ))}
                </div>

                <form
                  onSubmit={event => {
                    event.preventDefault();
                    ask();
                  }}
                >
                  <input
                    value={q}
                    onChange={event => setQ(event.target.value)}
                    placeholder="Ask a medical question…"
                    aria-label="Ask a medical question"
                    disabled={busy}
                  />

                  <button
                    className="primary"
                    type="submit"
                    disabled={busy || !q.trim()}
                    aria-label="Send question"
                  >
                    <Send size={17} />
                  </button>
                </form>

                <small className="disclaimer">
                  For project demonstration only. Not medical advice.
                </small>
              </section>
            </>
          )}

          {/* ENTITY EXPLORER PAGE */}
          {page === 'Entity Explorer' && (
            <>
              <div className="title">
                <h1>Entity Explorer</h1>
                <p>Search medical entities loaded from the Python API.</p>
              </div>

              <div className="search">
                <Search />

                <input
                  value={term}
                  onChange={event => setTerm(event.target.value)}
                  placeholder="Search medical entities…"
                  aria-label="Search medical entities"
                />
              </div>

              <div className="entities">
                {filteredEntities.map((entity, index) => (
                  <article className="entity" key={index}>
                    <Network />

                    <div>
                      <b>{name(entity)}</b>

                      <small>
                        {typeof entity === 'object'
                          ? entity.category ||
                            entity.type ||
                            entity.entity_type ||
                            'Medical entity'
                          : 'Medical entity'}
                      </small>
                    </div>
                  </article>
                ))}
              </div>

              {entities.length === 0 && (
                <div className="panel">
                  No entities loaded. Check that ontology_entities.json is
                  present and the API can read it.
                </div>
              )}

              {entities.length > 0 && filteredEntities.length === 0 && (
                <div className="panel">
                  No matching entities found. Try another search term.
                </div>
              )}
            </>
          )}
                    {/* RELATIONSHIP EXPLORER PAGE */}
          {page === 'Relationship Explorer' && (
            <>
              <div className="title">
                <h1>Relationship Explorer</h1>
                <p>
                  Explore extracted medical knowledge graph relationships.
                </p>
              </div>

              <div className="search">
                <Search />

                <input
                  value={term}
                  onChange={event => setTerm(event.target.value)}
                  placeholder="Search relationships..."
                  aria-label="Search relationships"
                />
              </div>

              <div className="entities">
                {filteredRelationships.map((item, index) => (
                  <article className="entity" key={item.id || index}>
                    <Network />

                    <div>
                      <b>
                        {item.source_name} → {item.relation} → {item.target_name}
                      </b>

                      <small>
                        Confidence: {typeof item.confidence === 'number'
                          ? `${(item.confidence * 100).toFixed(1)}%`
                          : 'Not available'}
                      </small>

                      <small>
                        Validation: {item.validation_status}
                      </small>
                    </div>
                  </article>
                ))}
              </div>

              {relationships.length === 0 && (
                <div className="panel">
                  No relationships loaded. Check the backend API.
                </div>
              )}

              {relationships.length > 0 &&
                filteredRelationships.length === 0 && (
                  <div className="panel">
                    No matching relationships found.
                  </div>
                )}
            </>
          )}
                    {/* INDEPENDENT GRAPH REASONING PAGE */}
          {page === 'Graph Reasoning' && (
            <>
              <div className="title">
                <h1>Graph Reasoning</h1>
                <p>
                  Explore direct relationships, multi-hop paths, and
                  structurally discovered candidate connections.
                </p>
              </div>

              {/* GRAPH STATISTICS */}
              <div className="panel">
                <div className="row">
                  <h3>Clinical Knowledge Graph</h3>
                  <button
                    type="button"
                    onClick={loadGraphStats}
                    disabled={graphBusy}
                  >
                    Refresh statistics
                  </button>
                </div>

                {graphStats ? (
                  <div className="entities">
                    <article className="entity">
                      <div>
                        <b>Entities: {graphStats.entities ?? 0}</b>
                        <small>Graph nodes</small>
                      </div>
                    </article>

                    <article className="entity">
                      <div>
                        <b>Relationships: {graphStats.relationships ?? 0}</b>
                        <small>Stored graph edges</small>
                      </div>
                    </article>

                    <article className="entity">
                      <div>
                        <b>
                          Unvalidated: {graphStats.unvalidated_relationships ?? 0}
                        </b>
                        <small>Relationships awaiting validation</small>
                      </div>
                    </article>
                  </div>
                ) : (
                  <small>Statistics not loaded. Select Refresh statistics.</small>
                )}
              </div>

{/* MEDICAL ENTITY DROPDOWN */}
<div className="panel">
  <h3>Select Medical Entity</h3>

  <p>
    Choose an entity from the medical knowledge graph
    to explore its relationships and reasoning paths.
  </p>

  <select
    value={graphSelectedEntity?.id || ''}
    onChange={(event) => {
      const selectedEntity = graphEntities.find(
        entity => entity.id === event.target.value
      );

      if (selectedEntity) {
        exploreGraphEntity(selectedEntity);
      }
    }}
    disabled={graphBusy || graphEntities.length === 0}
  >
    <option value="">
      {graphEntities.length === 0
        ? 'Loading medical entities...'
        : 'Choose a medical entity'}
    </option>

    {graphEntities.map(entity => (
      <option key={entity.id} value={entity.id}>
        {entity.name} ({entity.ontology_class || 'Entity'})
      </option>
    ))}
  </select>

  <small>
    {graphEntities.length} medical entities available
    for graph reasoning.
  </small>
</div>


              {graphError && (
                <div className="panel warn">
                  {graphError}
                </div>
              )}

              {graphBusy && (
                <div className="panel">
                  Exploring the clinical knowledge graph...
                </div>
              )}

              {/* SELECTED ENTITY */}
              {graphSelectedEntity && (
                <>
                  <div className="panel">
                    <h3>Selected entity</h3>
                    <h2>
                      {graphSelectedEntity.name ||
                        graphSelectedEntity.canonical_name ||
                        graphSelectedEntity.id}
                    </h2>

                    <small>
                      Type: {graphSelectedEntity.ontology_class || 'Not specified'}
                    </small>

                    <small>
                      Entity ID: {graphSelectedEntity.id}
                    </small>
                  </div>

                  

{/* VISUAL DIRECT RELATIONSHIP REASONING */}
<div className="panel">
  <h3>Medical Knowledge Graph</h3>
  <p>
    Visual exploration of incoming and outgoing
    relationships for the selected medical entity.
  </p>

  {[
    {
      title: "Outgoing Relationships",
      data: graphRelationships.outgoing_relationships || [],
      color: "#2563eb",
      direction: "outgoing"
    },
    {
      title: "Incoming Relationships",
      data: graphRelationships.incoming_relationships || [],
      color: "#0d9488",
      direction: "incoming"
    }
  ].map((group) => (
    <div key={group.direction} style={{ marginBottom: "24px" }}>
      <h4>{group.title} ({group.data.length})</h4>

      {group.data.length === 0 ? (
        <p>No {group.direction} relationships found.</p>
      ) : (
        group.data.map((rel, index) => {
          const source = rel.source || {};
          const target = rel.target || {};
          const isValidated =
            rel.validation_status === "VALIDATED";

          return (
            <div
              key={`${source.id}-${rel.relation}-${target.id}-${index}`}
              style={{
                border: "1px solid #d1d5db",
                borderRadius: "12px",
                padding: "18px",
                marginBottom: "14px",
                background: "var(--panel-bg, transparent)"
              }}
            >
              {/* RELATIONSHIP GRAPH */}
              <div style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flexWrap: "wrap",
                gap: "8px",
                padding: "12px 0"
              }}>
                {/* SOURCE NODE */}
                <div style={{
                  border: `2px solid ${group.color}`,
                  borderRadius: "10px",
                  padding: "12px",
                  minWidth: "110px",
                  textAlign: "center"
                }}>
                  <strong>{source.name || "Unknown"}</strong>
                  <div style={{
                    fontSize: "11px",
                    opacity: 0.7
                  }}>
                    {source.ontology_class || "Entity"}
                  </div>
                </div>

                {/* RELATION EDGE */}
                <div style={{
                  display: "flex",
                  flexDirection: "column",
                  alignItems: "center",
                  gap: "5px"
                }}>
                  <span style={{
                    color: group.color,
                    fontSize: "23px",
                    fontWeight: "bold"
                  }}>
                    {group.direction === "outgoing" ? "→" : "→"}
                  </span>

                  <span style={{
                    background: group.color,
                    color: "white",
                    borderRadius: "6px",
                    padding: "5px 8px",
                    fontSize: "11px",
                    fontWeight: "bold",
                    textAlign: "center"
                  }}>
                    {(rel.relation || "RELATED_TO")
                      .replaceAll("_", " ")}
                  </span>
                </div>

                {/* TARGET NODE */}
                <div style={{
                  border: `2px solid ${group.color}`,
                  borderRadius: "10px",
                  padding: "12px",
                  minWidth: "110px",
                  textAlign: "center"
                }}>
                  <strong>{target.name || "Unknown"}</strong>
                  <div style={{
                    fontSize: "11px",
                    opacity: 0.7
                  }}>
                    {target.ontology_class || "Entity"}
                  </div>
                </div>
              </div>

              {/* REASONING STATEMENT */}
              <div style={{
                background: "var(--secondary-bg, #f3f4f6)",
                borderRadius: "8px",
                padding: "12px",
                marginTop: "12px"
              }}>
                <strong>Reasoning explanation</strong>
                <p style={{ marginBottom: 0 }}>
                  The knowledge graph records a{" "}
                  {group.direction} relationship from{" "}
                  <strong>{source.name}</strong> to{" "}
                  <strong>{target.name}</strong> through the{" "}
                  <strong>
                    {(rel.relation || "").replaceAll("_", " ")}
                  </strong> relation.
                </p>
              </div>

              {/* EVIDENCE DETAILS */}
              <details style={{ marginTop: "12px" }}>
                <summary style={{
                  cursor: "pointer",
                  fontWeight: "600",
                  padding: "8px 0"
                }}>
                  View Evidence and Validation
                </summary>

                <div style={{ padding: "10px" }}>
                  {rel.evidence_preview?.sentence && (
                    <p>
                      <strong>Evidence:</strong>{" "}
                      {rel.evidence_preview.sentence}
                    </p>
                  )}

                  <p>
                    <strong>Evidence count:</strong>{" "}
                    {rel.evidence_count ?? 0}
                  </p>

                  <p>
                    <strong>Validation:</strong>{" "}
                    <span style={{
                      color: isValidated ? "#16a34a" : "#d97706",
                      fontWeight: "bold"
                    }}>
                      {rel.validation_status || "UNKNOWN"}
                    </span>
                  </p>

                  {rel.evidence_preview?.source_path && (
                    <p>
                      <strong>Source:</strong>{" "}
                      {rel.evidence_preview.source_path}
                    </p>
                  )}
                </div>
              </details>
            </div>
          );
        })
      )}
    </div>
  ))}
</div>



{/* VISUAL MULTI-HOP REASONING */}
<div className="panel">
  <h3>Multi-hop Graph Reasoning</h3>
  <p>
    The system explores connected medical entities using
    Breadth-First Search (BFS).
  </p>

  <div style={{ marginBottom: "18px" }}>
    <label><strong>Maximum reasoning hops:</strong></label>
    <select
      value={graphMaxHops}
      onChange={(event) =>
        setGraphMaxHops(Number(event.target.value))
      }
      style={{ marginLeft: "10px", padding: "8px" }}
    >
      {[1, 2, 3, 4, 5].map((hop) => (
        <option key={hop} value={hop}>
          {hop} {hop === 1 ? "Hop" : "Hops"}
        </option>
      ))}
    </select>

    <button
      onClick={() => exploreGraphEntity(graphSelectedEntity)}
      disabled={graphBusy || !graphSelectedEntity}
      style={{ marginLeft: "10px" }}
    >
      Explore Paths
    </button>
  </div>

  <div style={{
    display: "flex",
    gap: "12px",
    flexWrap: "wrap",
    marginBottom: "18px"
  }}>
    <div style={{
      padding: "14px",
      borderRadius: "10px",
      background: "#eff6ff",
      color: "#1d4ed8",
      minWidth: "130px"
    }}>
      <strong style={{ fontSize: "24px" }}>
        {graphPaths.length}
      </strong>
      <div>Paths discovered</div>
    </div>

    <div style={{
      padding: "14px",
      borderRadius: "10px",
      background: "#f0fdfa",
      color: "#0f766e",
      minWidth: "130px"
    }}>
      <strong style={{ fontSize: "24px" }}>
        {graphPaths.reduce(
          (sum, path) => sum + (path.hop_count || 0), 0
        )}
      </strong>
      <div>Total path hops</div>
    </div>

    <div style={{
      padding: "14px",
      borderRadius: "10px",
      background: "#fff7ed",
      color: "#c2410c",
      minWidth: "130px"
    }}>
      <strong style={{ fontSize: "24px" }}>
        {graphCandidates.length}
      </strong>
      <div>Candidate insights</div>
    </div>
  </div>

  {graphPaths.length === 0 ? (
    <p>No paths discovered for this entity and hop limit.</p>
  ) : (
    graphPaths.map((path, index) => {
      const entities = path.entities || [];
      const relationships = path.relationships || [];

      const allValidated =
        relationships.length > 0 &&
        relationships.every(
          (rel) => rel.validation_status === "VALIDATED"
        );

      return (
        <div
          key={`${path.start_entity?.id}-${path.end_entity?.id}-${index}`}
          style={{
            border: "1px solid #d1d5db",
            borderRadius: "12px",
            padding: "18px",
            marginBottom: "18px"
          }}
        >
          <div style={{
            display: "flex",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: "8px"
          }}>
            <h4>Reasoning Path {index + 1}</h4>

            <span style={{
              background: allValidated ? "#dcfce7" : "#fef3c7",
              color: allValidated ? "#166534" : "#92400e",
              borderRadius: "20px",
              padding: "5px 10px",
              fontSize: "12px",
              fontWeight: "bold"
            }}>
              {allValidated ? "VALIDATED" : "UNVALIDATED"}
            </span>
          </div>

          {/* CONNECTED ENTITY PATH */}
          <div style={{
            display: "flex",
            alignItems: "center",
            flexWrap: "wrap",
            justifyContent: "center",
            gap: "10px",
            padding: "18px 5px"
          }}>
            {entities.map((entity, entityIndex) => (
              <React.Fragment key={entity.id || entityIndex}>
                <div style={{
                  border: "2px solid #2563eb",
                  borderRadius: "10px",
                  padding: "12px",
                  minWidth: "110px",
                  textAlign: "center"
                }}>
                  <strong>{entity.name}</strong>
                  <div style={{
                    fontSize: "11px",
                    opacity: 0.7
                  }}>
                    {entity.ontology_class || "Entity"}
                  </div>
                </div>

                {entityIndex < relationships.length && (
                  <div style={{
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    gap: "5px"
                  }}>
                    <span style={{
                      color: "#2563eb",
                      fontSize: "25px",
                      fontWeight: "bold"
                    }}>
                      →
                    </span>
                    <span style={{
                      background: "#2563eb",
                      color: "white",
                      borderRadius: "6px",
                      padding: "5px 8px",
                      fontSize: "10px",
                      fontWeight: "bold"
                    }}>
                      {relationships[entityIndex]?.relation
                        ?.replaceAll("_", " ")}
                    </span>
                  </div>
                )}
              </React.Fragment>
            ))}
          </div>

          {/* REASONING STATEMENT */}
          <div style={{
            background: "var(--secondary-bg, #f3f4f6)",
            padding: "12px",
            borderRadius: "8px"
          }}>
            <strong>Reasoning statement</strong>
            <p>
              The graph traversal connects{" "}
              <strong>{path.start_entity?.name}</strong> to{" "}
              <strong>{path.end_entity?.name}</strong> through{" "}
              {relationships.length} stored relationship(s).
            </p>
            <p>
              <strong>Interpretation:</strong>{" "}
              {path.interpretation || "Graph traversal discovered this path."}
            </p>
            <p>
              <strong>Classification:</strong>{" "}
              {path.classification || "Not specified"}
            </p>
            <p>
              <strong>Path length:</strong> {path.hop_count} hops
            </p>
          </div>

          {/* RELATIONSHIP VALIDATION DETAILS */}
          <details style={{ marginTop: "12px" }}>
            <summary style={{
              cursor: "pointer",
              fontWeight: "600"
            }}>
              View relationship evidence and validation
            </summary>

            <div style={{ padding: "12px" }}>
              {relationships.map((rel, relIndex) => (
                <div
                  key={relIndex}
                  style={{
                    borderBottom: "1px solid #d1d5db",
                    padding: "10px 0"
                  }}
                >
                  <p>
                    <strong>
                      {rel.source?.name}
                      {" → "}
                      {rel.relation?.replaceAll("_", " ")}
                      {" → "}
                      {rel.target?.name}
                    </strong>
                  </p>
                  <p>
                    Validation:{" "}
                    {rel.validation_status || "UNKNOWN"}
                  </p>
                  {rel.confidence_metadata != null && (
                    <p>
                      Confidence metadata:{" "}
                      {Number(rel.confidence_metadata).toFixed(3)}
                    </p>
                  )}
                </div>
              ))}
            </div>
          </details>
        </div>
      );
    })
  )}

  <p style={{
    fontSize: "12px",
    color: "var(--text-secondary, #6b7280)",
    marginTop: "14px"
  }}>
    Notice: Paths represent graph connectivity only.
    They do not establish causation or clinical validity.
  </p>
</div>



                  
{/* CANDIDATE INSIGHT IDENTIFICATION */}
<div className="panel">
  <h3>Candidate Insight Identification</h3>

  <p>
    The system examines discovered graph paths to identify
    potential indirect connections between medical entities.
  </p>

  {graphCandidates.length === 0 ? (
    <div style={{
      padding: "14px",
      borderRadius: "8px",
      background: "#f3f4f6"
    }}>
      <strong>No candidate insights identified.</strong>
      <p>
        No paths currently satisfy the candidate insight
        identification conditions for this selected entity.
      </p>
    </div>
  ) : (
    graphCandidates.map((candidate, index) => (
      <div
        key={index}
        style={{
          border: "1px solid #d1d5db",
          borderRadius: "10px",
          padding: "16px",
          marginBottom: "14px"
        }}
      >
        <strong>Candidate Insight {index + 1}</strong>

        <p>
          <strong>Identified connection:</strong>
        </p>

        <p>
          {candidate.statement ||
            candidate.description ||
            "A potential indirect connection was identified in the graph."}
        </p>

        <p>
          <strong>Validation:</strong>{" "}
          {candidate.validation_status || "Requires review"}
        </p>

        <p>
          <strong>Interpretation:</strong> This is a
          graph-derived candidate observation, not a
          confirmed medical conclusion.
        </p>
      </div>
    ))
  )}
</div>
          
{/* EVIDENCE AND VALIDATION ANALYSIS */}
<div className="panel">
  <h3>Evidence and Validation Analysis</h3>

  <p>
    Review the evidence and validation status of the
    relationships discovered for the selected entity.
  </p>

  {(() => {
    const relationships = [
      ...(graphRelationships.outgoing_relationships || []),
      ...(graphRelationships.incoming_relationships || [])
    ];

    const validated = relationships.filter(
      rel => rel.validation_status === "VALIDATED"
    ).length;

    const unvalidated = relationships.filter(
      rel => rel.validation_status !== "VALIDATED"
    ).length;

    const totalEvidence = relationships.reduce(
      (sum, rel) => sum + (rel.evidence_count || 0),
      0
    );

    return (
      <>
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))",
          gap: "12px",
          marginBottom: "18px"
        }}>
          <div className="stat-card">
            <h2>{relationships.length}</h2>
            <p>Total Relationships</p>
          </div>

          <div className="stat-card">
            <h2>{validated}</h2>
            <p>Validated</p>
          </div>

          <div className="stat-card">
            <h2>{unvalidated}</h2>
            <p>Unvalidated</p>
          </div>

          <div className="stat-card">
            <h2>{totalEvidence}</h2>
            <p>Evidence Records</p>
          </div>
        </div>

        {relationships.map((rel, index) => (
          <div
            key={index}
            style={{
              border: "1px solid #d1d5db",
              borderRadius: "8px",
              padding: "14px",
              marginBottom: "12px"
            }}
          >
            <strong>
              {rel.source?.name} → {rel.target?.name}
            </strong>

            <p>
              Relationship: {rel.relation}
            </p>

            <p>
              Validation: {rel.validation_status}
            </p>

            <p>
              Evidence records: {rel.evidence_count || 0}
            </p>

            {rel.evidence_preview?.sentence && (
              <p>
                <strong>Evidence:</strong>{" "}
                {rel.evidence_preview.sentence}
              </p>
            )}

            {rel.evidence_preview?.source_path && (
              <p>
                <strong>Source document:</strong>{" "}
                {rel.evidence_preview.source_path}
              </p>
            )}
          </div>
        ))}

        {relationships.length === 0 && (
          <p>No relationship evidence is available.</p>
        )}
      </>
    );
  })()}
</div>
      </>
    )}
  </>
)}
          {/* PIPELINE AND TOOLS PAGE */}
          {page === 'Pipeline & Tools' && (
            <>
              <div className="title">
                <h1>Pipeline &amp; Tools</h1>

                <p>
                  Current implementation versus planned enhancements.
                </p>
              </div>

              <div className="tools">
                {[
                  ['Python', 'Backend processing', 'Implemented'],
                  ['SciSpaCy', 'Biomedical entity extraction', 'Implemented'],
                  ['UMLS', 'Medical concept linking', 'Implemented'],
                  ['JSON graph', 'Entity and relationship files', 'Implemented'],
                  ['Graph retriever', 'Search graph context', 'Existing component'],
                  ['Ollama', 'Local language model', 'Verify integration'],
                  ['React + Vite', 'Frontend dashboard', 'Implemented'],
                  ['FastAPI', 'Frontend-to-backend API', 'Connected API'],
                  ['Sentence-BERT / BioBERT', 'Biomedical embeddings', 'Embedding model'],
                  ['FAISS', 'Vector similarity search', 'Vector retrieval']
                ].map(([title, description, status]) => (
                  <article className="tool" key={title}>
                    <span>
                      <GitBranch size={18} />
                    </span>

                    <h3>{title}</h3>
                    <p>{description}</p>
                    <small>{status}</small>
                  </article>
                ))}
              </div>
            </>
          )}

          <footer>
            <span>MedGraph AI · Local project workspace</span>
            <span>Demo only — not for clinical diagnosis</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
