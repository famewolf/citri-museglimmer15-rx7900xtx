require_relative 'base'
require_relative 'sampling'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Muse Glimmer's reasoning strengths, sampling defaults and chat format,
  # as its GGUF and chat template give them.
  class MuseSampling < Sampling
    STRENGTHS = { 'low' => 8, 'medium' => 32, 'high' => 256, 'xhigh' => 512 }.freeze
    EFFORTS = STRENGTHS.keys.freeze
    DEFAULT_EFFORT = 'xhigh'.freeze
    CUTOFF_DATE = '2026-02-28'.freeze
    # The chat template's system message without a caller's system prompt.
    RECIPIENTS = <<~TEXT.chomp.freeze
      Use the appropriate recipient for each message:

      - "self": private reasoning and tool planning.
      - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
      - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

      # Valid recipients: "self", "commentary", "user".
    TEXT

    def self.preformatted?(text) = text.start_with?('<|start|>', '<|begin_of_text|>')

    def self.for_prompt(text, model:, raw_prompt: false, reasoning: nil, **options)
      raise ArgumentError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      reasoning ||= DEFAULT_EFFORT unless raw_prompt || preformatted?(text)
      new(model: model, reasoning: reasoning, **options)
    end

    def initialize(model:, reasoning: nil, draft: nil, temperature: nil, top_p: nil, top_k: nil, presence_penalty: nil, **options)
      unless reasoning.nil? || EFFORTS.include?(reasoning)
        raise ArgumentError, "Muse Glimmer reasoning must be one of #{EFFORTS.join(', ')}"
      end
      meta = model.metadata
      super(temperature: temperature || meta.fetch('general.sampling.temp', 1.0),
            top_p: top_p || meta.fetch('general.sampling.top_p', 1.0),
            top_k: top_k || meta.fetch('general.sampling.top_k', 64),
            presence_penalty: presence_penalty || 0.0, **options)
      @reasoning = reasoning
    end

    # Plain text becomes one user turn, escaped as the template escapes it.
    # A preformatted chat keeps its turns; a reasoning level replaces its
    # system message's strength.
    def format_prompt(text)
      return text unless @reasoning
      strength = "Reasoning strength: #{STRENGTHS.fetch(@reasoning)}."
      unless MuseSampling.preformatted?(text)
        user = text.gsub('<|', '< |').gsub('<image>', '< image>').gsub('<video>', '< video>')
        return "<|start|>system<|message|>#{system_message(strength)}<|eot|><|start|>user<|message|>#{user}<|eot|><|start|>assistant"
      end
      raise ArgumentError, 'reasoning expects a system message with a reasoning strength' unless text.match?(/Reasoning strength: \d+\./)
      text = text.sub(/Reasoning strength: \d+\./, strength)
      text += '<|start|>assistant' if text.end_with?('<|eot|>')
      raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.end_with?('<|start|>assistant')
      text
    end

    def system_message(strength)
      ['You are an open source large language model trained by Meta Superintelligence Labs',
       "Knowledge cutoff: #{CUTOFF_DATE}.", "Current date: #{Time.now.strftime('%Y-%m-%d')}.",
       strength, RECIPIENTS].join("\n\n")
    end

    # Keeps the reply to a MuseCallFormat, whose first state is format (nil
    # for any reply). token_ids: the model's TokenIds.
    def keep_to(format, token_ids)
      @format, @token_ids = format, token_ids
      self
    end

    # The reasoning temperature applies to messages addressed to "self". A
    # message's header, up to <|message|>, names its recipient.
    def for_generation(vocab, ids)
      return self if @format.nil? && (@reasoning_temperature.nil? || @reasoning_temperature == @temperature)
      dup.track(vocab)
    end

    protected def track(vocab)
      @vocab = vocab
      @marks = %w[<|message|> <|eom|> <|eot|> <|start|>].to_h { |t| [Vocab.tokens(vocab, t, true, false).fetch(0), t] }
      @answer_temperature = @temperature
      @reasoning_temperature ||= @temperature
      @header = +''
      self
    end

    def after_token(id)
      return self unless @vocab
      @format &&= @format.after(token(id))
      case @marks[id]
      when '<|message|>'
        @temperature = @header&.match?(/\bto=self\b/) ? @reasoning_temperature : @answer_temperature
        @header = nil
      when '<|eom|>', '<|eot|>', '<|start|>'
        @temperature = @answer_temperature
        @header = +''
      else
        @header << Vocab.piece(@vocab, id) if @header
      end
      self
    end

    # A token that the format refuses is drawn again among those it accepts,
    # as llama.cpp does with a grammar, so that the format has no effect on a
    # reply that keeps to it. The block gives the logits of all tokens. The
    # second draw gets another seed: reusing the first draw's times biases the
    # accepted tokens by how likely they were to lose the first race.
    def sample(row, seed, position)
      id = super
      return id if @format.nil? || @format.after(token(id))
      logits = yield.unpack('e*')
      ids = row.unpack('L<e'*(row.bytesize/8)).each_slice(2).map(&:first)
      ids |= @format.expected.flat_map { |t| t.is_a?(Symbol) ? [@marks.key(t.name)] : @token_ids.fetch(t) }
      ids = ids.select { |i| @format.after(token(i)) }.sort_by { |i| -logits[i] }.first(@top_k)
      Race.draw(ids.flat_map { |i| [i, logits[i]] }.pack('L<e'*ids.size), ids.size,
                @temperature, @top_p, @min_p, self.class.redraw_seed(seed), position)
    end

    # The seed of the redraw, mixed with SplitMix64 as src/race.c mixes the
    # seed, so that it is reproducible and apart from the seed itself and its
    # neighbors.
    MASK64 = 2**64-1
    def self.redraw_seed(seed)
      z = (seed + 0x9e3779b97f4a7c15) & MASK64
      z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
      z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK64
      z ^ (z >> 31)
    end

    # A token as MuseCallFormat takes it.
    private def token(id)
      return @marks[id].to_sym if @marks.key?(id)
      text = Vocab.piece(@vocab, id)
      text.empty? ? :special : text
    end

    def greedy_throughout? = [@answer_temperature || @temperature, @reasoning_temperature || @temperature].all?(&:zero?)
  end

  # The tokens of each text, from a table made when it is first needed.
  class TokenIds
    def initialize(vocab) = @vocab = vocab

    # The tokens with this text, none if there is no such token.
    def fetch(text)
      @ids ||= Vocab.size(@vocab).times.group_by { |id| Vocab.piece(@vocab, id) }
      @ids.fetch(text.b, [])
    end
  end
end
