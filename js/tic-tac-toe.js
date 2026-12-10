/*
 * GameBoard factory
 *
 * Creates and manages the internal 3x3 board state.
 * Row-major indexing (idx = row * 3 + col) matches the Python RL environment 1-to-1.
 */
function gameBoard(row = 3, col = 3) {
    const boardState = [];

    function reset() {
        for (let i = 0; i < row; i++) {
            boardState[i] = [];
            for (let j = 0; j < col; j++) {
                boardState[i][j] = "";
            }
        }
    }
    reset();

    function isEmpty(r, c) {
        return boardState[r][c] === "";
    }

    function getToken(r, c) {
        return boardState[r][c];
    }

    function placeToken(r, c, token) {
        boardState[r][c] = token;
    }

    function toStateString() {
        let state = "";
        for (let i = 0; i < row; i++) {
            for (let j = 0; j < col; j++) {
                state += boardState[i][j] === "" ? "_" : boardState[i][j];
            }
        }
        return state;
    }

    function getValidActions() {
        const actions = [];
        for (let i = 0; i < row; i++) {
            for (let j = 0; j < col; j++) {
                if (boardState[i][j] === "") {
                    actions.push(i * col + j);
                }
            }
        }
        return actions;
    }

    return { reset, isEmpty, getToken, placeToken, toStateString, getValidActions };
}

/*
 * Player factory
 *
 * Stores each player's name, marker ('X' or 'O'), and whether controlled by Q-Learning AI.
 */
function player(name, marker, aiControlled = false) {
    function getName() {
        return name;
    }

    function getMarker() {
        return marker;
    }

    function isAI() {
        return aiControlled;
    }

    return { getName, getMarker, isAI };
}

/*
 * GameController module
 *
 * Coordinates core Tic-Tac-Toe rules, turn flow, win/tie detection, and board state.
 */
const gameController = (() => {
    const WIN_LINES = [
        [[0, 0], [0, 1], [0, 2]],
        [[1, 0], [1, 1], [1, 2]],
        [[2, 0], [2, 1], [2, 2]],
        [[0, 0], [1, 0], [2, 0]],
        [[0, 1], [1, 1], [2, 1]],
        [[0, 2], [1, 2], [2, 2]],
        [[0, 0], [1, 1], [2, 2]],
        [[0, 2], [1, 1], [2, 0]],
    ];

    const board = gameBoard(3, 3);
    const players = [player("Player 1", "X", false), player("Player 2", "O", false)];
    let currentPlayer = players[0];
    let winningCells = [];

    function setPlayers(p1Config, p2Config) {
        const p1Name = typeof p1Config === "string" ? p1Config : p1Config.name;
        const p1AI = typeof p1Config === "object" && Boolean(p1Config.isAI);
        const p2Name = typeof p2Config === "string" ? p2Config : p2Config.name;
        const p2AI = typeof p2Config === "object" && Boolean(p2Config.isAI);

        players[0] = player(p1Name || "Player 1", "X", p1AI);
        players[1] = player(p2Name || "Player 2", "O", p2AI);

        resetGame();
    }

    function switchPlayer() {
        currentPlayer = currentPlayer === players[0] ? players[1] : players[0];
    }

    function resetGame() {
        board.reset();
        winningCells = [];
        currentPlayer = players[0];
    }

    function getToken(row, col) {
        return board.getToken(row, col);
    }

    function getBoardStateString() {
        return board.toStateString();
    }

    function getValidActions() {
        return board.getValidActions();
    }

    function getCurrentPlayer() {
        return currentPlayer;
    }

    function getPlayers() {
        return [players[0], players[1]];
    }

    function isCurrentTurnAI() {
        return currentPlayer.isAI();
    }

    function findWinningLine(token) {
        for (const line of WIN_LINES) {
            if (line.every(([r, c]) => board.getToken(r, c) === token)) {
                return line;
            }
        }
        return null;
    }

    function isTie() {
        return board.getValidActions().length === 0;
    }

    function getGameResult() {
        if (findWinningLine(currentPlayer.getMarker())) {
            return "win";
        }
        if (isTie()) {
            return "tie";
        }
        return "active";
    }

    function makeMove(row, col) {
        if (getGameResult() !== "active" || !board.isEmpty(row, col)) {
            return false;
        }

        const marker = currentPlayer.getMarker();
        board.placeToken(row, col, marker);

        const winLine = findWinningLine(marker);
        if (winLine) {
            winningCells = winLine;
            return true;
        }

        if (!isTie()) {
            switchPlayer();
        }
        return true;
    }

    function getWinningCells() {
        return winningCells;
    }

    function getWinnerName() {
        return currentPlayer.getName();
    }

    function getWinnerMarker() {
        return currentPlayer.getMarker();
    }

    return {
        setPlayers,
        resetGame,
        getToken,
        getBoardStateString,
        getValidActions,
        getCurrentPlayer,
        getPlayers,
        isCurrentTurnAI,
        makeMove,
        getGameResult,
        getWinningCells,
        getWinnerName,
        getWinnerMarker,
    };
})();

/*
 * UIController IIFE module
 *
 * Handles DOM rendering, setup modal (vs AI / 2P), Q-Learning AI turn scheduling,
 * live Q-Value overlay inspection, score tracking, and end-of-round messages.
 */
const uiController = (() => {
    const AI_THINK_DELAY_MS = 320;

    const uiBoard = document.querySelector(".board");
    const nameDialog = document.querySelector("#name");
    const setupForm = document.querySelector("#setup-form");
    const endDialog = document.querySelector("#game-end-msg");

    const aiSetupEl = document.querySelector(".ai-setup");
    const pvpSetupEl = document.querySelector(".pvp-setup");
    const aiLoadStatusEl = document.querySelector("#ai-load-status");
    const headerSubtitleEl = document.querySelector("#header-subtitle");

    const cardP1 = document.querySelector("#card-p1");
    const cardP2 = document.querySelector("#card-p2");
    const p1NameEl = document.querySelector(".p1-name");
    const p2NameEl = document.querySelector(".p2-name");
    const p1RoleEl = document.querySelector("#p1-role");
    const p2RoleEl = document.querySelector("#p2-role");
    const p1ScoreEl = document.querySelector(".p1-score");
    const p2ScoreEl = document.querySelector(".p2-score");
    const tieScoreEl = document.querySelector("#tie-score");
    const turnStatusEl = document.querySelector("#turn-status");

    const qToggleBtn = document.querySelector("#q-toggle-btn");
    const aiMetaBadgeEl = document.querySelector("#ai-meta-badge");
    const aiDecisionLogEl = document.querySelector("#ai-decision-log");

    let gameStarted = false;
    let gameMode = "ai";
    let aiStage = "trained"; // "untrained" (random, 0 ep) | "trained" (Q-Table, 200k ep)
    let showQValues = false;
    let isAiThinking = false;
    let aiTimerId = null;
    let turnGeneration = 0;
    const scores = { X: 0, O: 0, tie: 0 };

    function cancelPendingAI() {
        turnGeneration += 1;
        if (aiTimerId !== null) {
            clearTimeout(aiTimerId);
            aiTimerId = null;
        }
        isAiThinking = false;
        uiBoard.classList.remove("is-locked");
    }

    function formatQ(value) {
        const sign = value > 0 ? "+" : "";
        return `${sign}${value.toFixed(2)}`;
    }

    function updateMetadataBanner() {
        if (gameMode === "ai" && aiStage === "untrained") {
            aiMetaBadgeEl.textContent = "0 episodes • 0 states (Random / Q = 0.00)";
            return;
        }
        const meta = qLearningAI.getMetadata();
        if (!meta) {
            aiMetaBadgeEl.textContent = "Q-Table belum termuat";
            return;
        }
        const totalStates =
            (meta.states_learned?.X || 0) + (meta.states_learned?.O || 0);
        const rw = meta.reward_config;
        const rewardSummary = rw
            ? `R: ${rw.win}/${rw.loss}/${rw.tie}/${rw.step}`
            : "";
        aiMetaBadgeEl.textContent = `${totalStates.toLocaleString()} states • ${rewardSummary}`;
    }

    function updateSetupStatusNote() {
        const selectedStage = setupForm.querySelector('input[name="ai-stage"]:checked')?.value || "trained";
        if (selectedStage === "untrained") {
            aiLoadStatusEl.textContent =
                "Mode Sebelum Dilatih: Q-Table kosong (0 episode, semua Q = 0.00) — AI melangkah acak.";
            aiLoadStatusEl.classList.remove("is-error");
            aiLoadStatusEl.classList.add("is-untrained");
            return;
        }

        aiLoadStatusEl.classList.remove("is-untrained");
        if (qLearningAI.isReady()) {
            const meta = qLearningAI.getMetadata() || {};
            const states = (meta.states_learned?.X || 0) + (meta.states_learned?.O || 0);
            const preset = meta.preset || "custom";
            aiLoadStatusEl.textContent = `Q-Table siap: ${states.toLocaleString()} states • Preset "${preset}" (0% loss)`;
            aiLoadStatusEl.classList.remove("is-error");
        } else {
            aiLoadStatusEl.textContent = "Q-Table belum tersedia. Jalankan `python rl/train.py` terlebih dahulu.";
            aiLoadStatusEl.classList.add("is-error");
        }
    }

    function updateScoreUI() {
        p1ScoreEl.textContent = String(scores.X);
        p2ScoreEl.textContent = String(scores.O);
        tieScoreEl.textContent = String(scores.tie);
    }

    function updateTurnIndicators() {
        const result = gameController.getGameResult();
        const cur = gameController.getCurrentPlayer();
        const curMarker = cur.getMarker();

        cardP1.classList.toggle("active-turn", result === "active" && curMarker === "X");
        cardP2.classList.toggle("active-turn", result === "active" && curMarker === "O");

        turnStatusEl.classList.remove("p1-turn", "p2-turn");

        if (result === "win") {
            turnStatusEl.textContent = `Pemenang: ${gameController.getWinnerName()} (${gameController.getWinnerMarker()})`;
            turnStatusEl.classList.add(gameController.getWinnerMarker() === "X" ? "p1-turn" : "p2-turn");
            return;
        }
        if (result === "tie") {
            turnStatusEl.textContent = "Hasil: Seri (Tie)";
            return;
        }

        if (isAiThinking) {
            turnStatusEl.textContent = `${cur.getName()} (${curMarker}) berpikir...`;
        } else {
            turnStatusEl.textContent = `Giliran: ${cur.getName()} (${curMarker})`;
        }
        turnStatusEl.classList.add(curMarker === "X" ? "p1-turn" : "p2-turn");
    }

    function buildQOverlayMap() {
        if (!showQValues || gameController.getGameResult() !== "active") {
            return { map: null, bestQ: null };
        }

        const validActions = gameController.getValidActions();
        if (validActions.length === 0) {
            return { map: null, bestQ: null };
        }

        // Pada mode Belum Dilatih, Q-Table masih kosong (seluruh Q = 0.00)
        if (gameMode === "ai" && aiStage === "untrained") {
            const untrained = qLearningAI.getUntrainedActionValues(validActions);
            const map = new Map();
            for (const item of untrained) {
                map.set(item.action, item.qValue);
            }
            return { map, bestQ: null };
        }

        if (!qLearningAI.isReady()) {
            return { map: null, bestQ: null };
        }

        const marker = gameController.getCurrentPlayer().getMarker();
        const stateStr = gameController.getBoardStateString();
        const ranked = qLearningAI.getActionValues(marker, stateStr, validActions);
        const map = new Map();
        for (const item of ranked) {
            map.set(item.action, item.qValue);
        }
        return { map, bestQ: ranked[0].qValue };
    }

    function displayBoard() {
        const winSet = new Set(
            gameController.getWinningCells().map(([r, c]) => `${r},${c}`)
        );
        const { map: qMap, bestQ } = buildQOverlayMap();

        for (let row = 0; row < 3; row++) {
            for (let col = 0; col < 3; col++) {
                const cellValue = gameController.getToken(row, col);
                const cell = document.createElement("div");
                cell.classList.add("cell");
                cell.dataset.row = row;
                cell.dataset.col = col;

                if (cellValue !== "") {
                    cell.textContent = cellValue;
                    cell.classList.add("filled", cellValue === "X" ? "p1" : "p2");
                    if (winSet.has(`${row},${col}`)) {
                        cell.classList.add("win-cell");
                    }
                } else if (qMap !== null) {
                    const actionIdx = row * 3 + col;
                    if (qMap.has(actionIdx)) {
                        const qVal = qMap.get(actionIdx);
                        const badge = document.createElement("span");
                        badge.classList.add("q-badge");
                        if (qVal > 0.05) {
                            badge.classList.add("q-pos");
                        } else if (qVal < -0.05) {
                            badge.classList.add("q-neg");
                        }
                        badge.textContent = formatQ(qVal);
                        cell.appendChild(badge);

                        if (bestQ !== null && Math.abs(qVal - bestQ) <= 1e-9) {
                            cell.classList.add("best-q");
                        }
                    }
                }

                uiBoard.appendChild(cell);
            }
        }
    }

    function render() {
        uiBoard.innerHTML = "";
        displayBoard();
        updateTurnIndicators();
    }

    function handlePostMove() {
        render();

        const result = gameController.getGameResult();
        if (result !== "active") {
            if (result === "win") {
                scores[gameController.getWinnerMarker()] += 1;
            } else {
                scores.tie += 1;
            }
            updateScoreUI();
            showGameResult();
            return;
        }

        maybeScheduleAIMove();
    }

    function maybeScheduleAIMove() {
        if (!gameStarted || gameController.getGameResult() !== "active") {
            return;
        }
        if (!gameController.isCurrentTurnAI()) {
            return;
        }
        if (aiStage === "trained" && !qLearningAI.isReady()) {
            aiDecisionLogEl.textContent = "Q-Table belum termuat — jalankan `python rl/train.py`.";
            return;
        }

        const myGeneration = turnGeneration;
        isAiThinking = true;
        uiBoard.classList.add("is-locked");
        updateTurnIndicators();

        aiTimerId = setTimeout(() => {
            aiTimerId = null;
            if (myGeneration !== turnGeneration) {
                return;
            }

            const cur = gameController.getCurrentPlayer();
            const marker = cur.getMarker();
            const stateStr = gameController.getBoardStateString();
            const validActions = gameController.getValidActions();

            const decision =
                aiStage === "untrained"
                    ? qLearningAI.chooseRandomMove(marker, stateStr, validActions)
                    : qLearningAI.chooseBestMove(marker, stateStr, validActions);

            isAiThinking = false;
            uiBoard.classList.remove("is-locked");

            if (!decision) {
                render();
                return;
            }

            if (decision.isRandom) {
                aiDecisionLogEl.textContent =
                    `[Sebelum Dilatih • 0 ep] AI (${marker}) pilih ACAK baris ${decision.row + 1}, ` +
                    `kolom ${decision.col + 1} [Q = 0.00 • eksplorasi acak murni]`;
            } else {
                const altPreview = decision.rankedMoves
                    .slice(1, 3)
                    .map((m) => `(${m.row + 1},${m.col + 1}):${formatQ(m.qValue)}`)
                    .join(", ");

                aiDecisionLogEl.textContent =
                    `[Sesudah Dilatih] AI (${marker}) pilih baris ${decision.row + 1}, kolom ${decision.col + 1} ` +
                    `[Q = ${formatQ(decision.qValue)}]` +
                    (altPreview ? ` • Opsi lain: ${altPreview}` : "");
            }

            gameController.makeMove(decision.row, decision.col);
            handlePostMove();
        }, AI_THINK_DELAY_MS);
    }

    function renderMove(event) {
        if (!gameStarted || isAiThinking || gameController.isCurrentTurnAI()) {
            return;
        }

        const cell = event.target.closest(".cell");
        if (!cell) {
            return;
        }

        const row = Number(cell.dataset.row);
        const col = Number(cell.dataset.col);

        const moved = gameController.makeMove(row, col);
        if (!moved) {
            return;
        }

        handlePostMove();
    }

    function showGameResult() {
        const result = gameController.getGameResult();
        const msgTitle = endDialog.querySelector("h2");
        const msgSub = endDialog.querySelector(".end-subtext");

        if (result === "win") {
            const winner = gameController.getWinnerName();
            const marker = gameController.getWinnerMarker();
            msgTitle.textContent = `${winner} (${marker}) Menang!`;
            if (gameController.getCurrentPlayer().isAI()) {
                msgSub.textContent =
                    aiStage === "untrained"
                        ? "AI acak (0 episode) kebetulan menang lewat langkah random."
                        : "AI menemukan jalur kemenangan murni dari Q-Table.";
            } else {
                msgSub.textContent =
                    gameMode === "ai" && aiStage === "untrained"
                        ? "AI belum dilatih (random) masih mudah dikalahkan."
                        : "Mantap! Berhasil mengalahkan lawan.";
            }
        } else {
            msgTitle.textContent = "Permainan Seri (Tie)!";
            if (gameMode === "ai") {
                msgSub.textContent =
                    aiStage === "untrained"
                        ? "Hasil imbang melawan AI acak (sebelum dilatih)."
                        : "Imbang melawan AI Q-Learning yang sudah optimal.";
            } else {
                msgSub.textContent = "Kedua pemain sama kuat di ronde ini.";
            }
        }

        endDialog.showModal();
    }

    function syncModeFields() {
        const selectedMode = setupForm.querySelector('input[name="game-mode"]:checked').value;
        const isAiMode = selectedMode === "ai";
        aiSetupEl.classList.toggle("is-hidden", !isAiMode);
        pvpSetupEl.classList.toggle("is-hidden", isAiMode);
    }

    function setGameStage(event) {
        event.preventDefault();
        cancelPendingAI();

        gameMode = setupForm.querySelector('input[name="game-mode"]:checked').value;
        scores.X = 0;
        scores.O = 0;
        scores.tie = 0;
        updateScoreUI();

        if (gameMode === "ai") {
            const humanName = setupForm.querySelector("#human-name").value.trim() || "Player";
            const humanMarker = setupForm.querySelector('input[name="human-marker"]:checked').value;
            aiStage = setupForm.querySelector('input[name="ai-stage"]:checked')?.value || "trained";
            const isUntrained = aiStage === "untrained";
            const aiName = isUntrained ? "Random AI (0 ep)" : "Q-Learning AI";

            if (humanMarker === "X") {
                gameController.setPlayers(
                    { name: humanName, isAI: false },
                    { name: aiName, isAI: true }
                );
            } else {
                gameController.setPlayers(
                    { name: aiName, isAI: true },
                    { name: humanName, isAI: false }
                );
            }
            headerSubtitleEl.textContent = isUntrained
                ? "SEBELUM DILATIH • Random AI (0 Episode, Q-Table Kosong)"
                : "SESUDAH DILATIH • Q-Learning AI (200.000 Episode, 4.520 States)";
            aiDecisionLogEl.textContent = isUntrained
                ? (humanMarker === "X"
                    ? "[Sebelum Dilatih] Giliran kamu (X) — AI akan membalas secara acak (Q = 0.00)."
                    : "[Sebelum Dilatih] AI (X) jalan duluan memilih kotak secara acak...")
                : (humanMarker === "X"
                    ? "[Sesudah Dilatih] Giliran kamu (X) — AI siap membalas berdasarkan Q-Table."
                    : "[Sesudah Dilatih] AI (X) jalan duluan mengambil langkah pembuka dari Q-Table...");
        } else {
            aiStage = "trained";
            const p1Name = setupForm.querySelector("#player1").value.trim() || "Player 1";
            const p2Name = setupForm.querySelector("#player2").value.trim() || "Player 2";
            gameController.setPlayers(
                { name: p1Name, isAI: false },
                { name: p2Name, isAI: false }
            );
            headerSubtitleEl.textContent = "Mode 2 Pemain • Klik 'Show Q' untuk melihat analisis Q-Table";
            aiDecisionLogEl.textContent = "Mode 2 Pemain aktif. Aktifkan 'Show Q' kapan saja untuk melihat nilai Q-Table.";
        }

        const [p1, p2] = gameController.getPlayers();
        p1NameEl.textContent = p1.getName();
        p2NameEl.textContent = p2.getName();
        const aiBadgeText = aiStage === "untrained" ? "Random AI" : "Trained AI";
        p1RoleEl.textContent = p1.isAI() ? aiBadgeText : "Human";
        p2RoleEl.textContent = p2.isAI() ? aiBadgeText : "Human";

        updateMetadataBanner();
        gameStarted = true;
        nameDialog.close();
        render();
        maybeScheduleAIMove();
    }

    function startFreshRound() {
        cancelPendingAI();
        gameController.resetGame();
        if (gameMode === "ai") {
            aiDecisionLogEl.textContent = gameController.isCurrentTurnAI()
                ? "Ronde baru dimulai — AI (X) mengambil langkah pembuka..."
                : "Ronde baru dimulai — giliran kamu (X) duluan.";
        }
        render();
        maybeScheduleAIMove();
    }

    function setEventListeners() {
        uiBoard.addEventListener("click", renderMove);
        setupForm.addEventListener("submit", setGameStage);

        const modeRadios = setupForm.querySelectorAll('input[name="game-mode"]');
        modeRadios.forEach((radio) => radio.addEventListener("change", syncModeFields));

        const stageRadios = setupForm.querySelectorAll('input[name="ai-stage"]');
        stageRadios.forEach((radio) => radio.addEventListener("change", updateSetupStatusNote));

        // Cegah dialog setup ditutup pakai Escape sebelum game pertama dimulai
        nameDialog.addEventListener("cancel", (event) => {
            if (!gameStarted) {
                event.preventDefault();
            }
        });

        document.querySelector(".clear-btn").addEventListener("click", () => {
            if (!gameStarted) return;
            startFreshRound();
        });

        document.querySelector(".new-game-btn").addEventListener("click", () => {
            cancelPendingAI();
            gameController.resetGame();
            render();
            nameDialog.showModal();
        });

        qToggleBtn.addEventListener("click", () => {
            showQValues = !showQValues;
            qToggleBtn.classList.toggle("is-active", showQValues);
            qToggleBtn.setAttribute("aria-pressed", String(showQValues));
            qToggleBtn.textContent = showQValues ? "Hide Q" : "Show Q";
            render();
        });

        document.querySelector(".new-round").addEventListener("click", () => {
            endDialog.close();
            startFreshRound();
        });

        document.querySelector(".change-mode-btn").addEventListener("click", () => {
            endDialog.close();
            cancelPendingAI();
            gameController.resetGame();
            render();
            nameDialog.showModal();
        });
    }

    async function initializeGame() {
        setEventListeners();
        syncModeFields();
        render();
        nameDialog.showModal();

        const status = await qLearningAI.load("./rl/q_table.json");
        updateSetupStatusNote();
        if (status.loaded) {
            updateMetadataBanner();
        } else {
            aiMetaBadgeEl.textContent = "Q-Table tidak ditemukan";
        }
    }

    initializeGame();
})();
