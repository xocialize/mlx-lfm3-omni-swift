import MLXToolKit

/// A request's message list in the shape both generation paths template it: the (joined) system
/// prompt, then every non-system turn in order, exactly as received.
struct SessionTranscript: Sendable, Equatable {
    /// All system turns joined with a blank line, in message order. Empty when the request
    /// carries no system message. Position within the message list is deliberately erased:
    /// system content is hoisted to the front of the prompt either way.
    var systemPrompt: String
    /// Every non-system turn, in order, exactly as received.
    var turns: [ChatMessage]

    init(systemPrompt: String, turns: [ChatMessage]) {
        self.systemPrompt = systemPrompt
        self.turns = turns
    }

    /// Decompose an incoming request's message list.
    init(messages: [ChatMessage]) {
        self.systemPrompt = messages
            .filter { $0.role == .system }
            .map(\.content)
            .joined(separator: "\n\n")
        self.turns = messages.filter { $0.role != .system }
    }
}
