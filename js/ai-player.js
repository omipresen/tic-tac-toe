/*
 * Q-Learning AI Inference Module (Pure Q-Table Lookup)
 *
 * Tidak ada aturan strategi manual (hardcoded rules) di sini.
 * AI mengambil keputusan sepenuhnya secara greedy (epsilon = 0) berdasarkan
 * nilai Q(s, a) hasil training self-play dari `rl/q_table.json`
 * (dengan fallback otomatis ke `window.Q_TABLE_DATA` agar tetap jalan via file://).
 */
const qLearningAI = (() => {
    let qTable = null;
    let metadata = null;
    let loadSource = null;
    let loadPromise = null;

    async function load(jsonUrl = "./rl/q_table.json") {
        if (qTable) {
            return { loaded: true, source: loadSource, metadata };
        }
        if (loadPromise) {
            return loadPromise;
        }

        loadPromise = (async () => {
            // Prioritaskan fetch JSON saat berjalan lewat HTTP/HTTPS agar selalu fresh
            if (window.location.protocol !== "file:") {
                try {
                    const response = await fetch(jsonUrl, { cache: "no-store" });
                    if (response.ok) {
                        const data = await response.json();
                        if (data && data.q_table && data.q_table.X && data.q_table.O) {
                            qTable = data.q_table;
                            metadata = data.metadata || null;
                            loadSource = "fetch";
                            return { loaded: true, source: loadSource, metadata };
                        }
                    }
                } catch (_err) {
                    // Fallback ke bundle JS lokal jika fetch gagal
                }
            }

            if (
                window.Q_TABLE_DATA &&
                window.Q_TABLE_DATA.q_table &&
                window.Q_TABLE_DATA.q_table.X &&
                window.Q_TABLE_DATA.q_table.O
            ) {
                qTable = window.Q_TABLE_DATA.q_table;
                metadata = window.Q_TABLE_DATA.metadata || null;
                loadSource = "bundle";
                return { loaded: true, source: loadSource, metadata };
            }

            return {
                loaded: false,
                source: null,
                metadata: null,
                error: "Q-Table belum tersedia. Jalankan `python rl/train.py` terlebih dahulu.",
            };
        })();

        return loadPromise;
    }

    function isReady() {
        return qTable !== null;
    }

    function getMetadata() {
        return metadata;
    }

    function getLoadSource() {
        return loadSource;
    }

    function getActionValues(marker, stateString, validActions) {
        const markerTable = qTable ? qTable[marker] : null;
        const stateEntry = markerTable ? markerTable[stateString] : null;

        const evaluated = validActions.map((action) => {
            const key = String(action);
            const hasEntry = stateEntry !== null && stateEntry !== undefined && Object.prototype.hasOwnProperty.call(stateEntry, key);
            const qValue = hasEntry ? Number(stateEntry[key]) : 0.0;
            return {
                action,
                row: Math.floor(action / 3),
                col: action % 3,
                qValue,
                known: hasEntry,
            };
        });

        evaluated.sort((a, b) => {
            if (Math.abs(b.qValue - a.qValue) > 1e-12) {
                return b.qValue - a.qValue;
            }
            return a.action - b.action;
        });

        return evaluated;
    }

    function getUntrainedActionValues(validActions) {
        return validActions.map((action) => ({
            action,
            row: Math.floor(action / 3),
            col: action % 3,
            qValue: 0.0,
            known: false,
        }));
    }

    function chooseRandomMove(marker, stateString, validActions) {
        if (!validActions || validActions.length === 0) {
            return null;
        }

        const idx = Math.floor(Math.random() * validActions.length);
        const action = validActions[idx];
        const rankedMoves = getUntrainedActionValues(validActions);

        return {
            action,
            row: Math.floor(action / 3),
            col: action % 3,
            qValue: 0.0,
            rankedMoves,
            stateString,
            stateKnown: false,
            isRandom: true,
        };
    }

    function chooseBestMove(marker, stateString, validActions) {
        if (!validActions || validActions.length === 0) {
            return null;
        }

        const rankedMoves = getActionValues(marker, stateString, validActions);
        const best = rankedMoves[0];
        const stateKnown = Boolean(qTable && qTable[marker] && qTable[marker][stateString]);

        return {
            action: best.action,
            row: best.row,
            col: best.col,
            qValue: best.qValue,
            rankedMoves,
            stateString,
            stateKnown,
            isRandom: false,
        };
    }

    return {
        load,
        isReady,
        getMetadata,
        getLoadSource,
        getActionValues,
        getUntrainedActionValues,
        chooseRandomMove,
        chooseBestMove,
    };
})();
