require 'minitest/autorun'
require 'minitest/mock'
$LOAD_PATH.unshift(File.expand_path('../lib', __dir__))
require 'citri/engine/museglimmer15/rx7900xtx/contextngram'

# The drafter around DFlash2's, by itself and in the decoding rounds, without a
# GPU.
class ContextNgramTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX
  Ngram = M::ContextNgram
  WINDOW = Ngram::Lookup::WINDOW

  def lookup(ids) = Ngram::Lookup.new.tap { |lookup| lookup.add(ids) }

  def test_short_prompt_and_packed_alignment
    (0..3).each { |size| assert_nil lookup([1]*size).propose(7) }
    # The suffix occurs one byte into the first packed word.
    prefix = (1..16).to_a
    assert_nil lookup(prefix.map { |id| id << 8 } + [0]*16 + prefix).propose(15)
  end

  def test_matching_and_continuation_stop_at_images
    prefix = (1..16).to_a
    image = -(1 << 48)
    assert_nil lookup(prefix + [image] + [1]*8 + prefix).propose(15)
    assert_equal [42]*6, lookup(prefix + [42]*6 + [image] + prefix).propose(15)
    split = prefix.first(8) + [image] + prefix.last(8)
    assert_nil lookup(split + [70]*15 + split).propose(15)
  end

  def test_window_expires_matches_even_after_compaction
    prefix = (1..16).to_a
    text = lookup(prefix + [42]*(WINDOW-prefix.size))
    text.add([0]*(WINDOW-prefix.size))
    text.add(prefix)
    assert_nil text.propose(15)
    text.add((100..115).to_a + prefix)
    assert_equal (100..106).to_a, text.propose(7)
  end

  def test_distance_threshold_and_row_limit
    prefix = (1..8).to_a
    assert_nil lookup(prefix + [42]*(2047-prefix.size) + prefix).propose(7)
    far = prefix + [42]*(2048-prefix.size) + prefix
    [7, 15].each { |limit| assert_equal [42]*limit, lookup(far).propose(limit) }
  end

  def test_longest_match_then_most_recent
    prefix = (1..20).to_a
    text = prefix + [41]*15 + prefix + [42]*15 + prefix.last(16) + [43]*15
    assert_equal [42]*15, lookup(text+prefix).propose(15)
  end

  def test_tracking_resumes_after_edit_and_stops_after_miss
    prefix = (1..16).to_a
    text = lookup(prefix + (100..160).to_a + prefix)
    assert_equal (100..114).to_a, text.propose(15)
    text.accepted(4)
    text.add([100, 101, 102, 103, 999, 105, 106, 107])
    assert_equal (108..114).to_a, text.propose(7)
    text.accepted(0)
    text.add([888, 109, 110, 111])
    assert_nil text.propose(7)
  end

  def test_tracking_expires_after_32_tokens
    prefix = (1..16).to_a
    [32, 33].each do |n|
      text = lookup(prefix + (100..160).to_a + prefix)
      text.propose(15)
      text.accepted(4)
      text.add((100..103).to_a + [999]*(n-7) + (100+n-3...100+n).to_a)
      n == 32 ? assert_equal((132..138).to_a, text.propose(7)) : assert_nil(text.propose(7))
    end
  end

  # DFlash2's tokens in a round that verifies sixteen rows, which takes 24 ms.
  DRAFT = [999]*15
  COPY = (100..114).to_a

  def test_a_match_is_first_compared
    comparison = Ngram::Comparison.new
    refute comparison.lookup?
    comparison.round(0, COPY, DRAFT)
    comparison.result([100, 101, 102, 103])
    assert comparison.lookup?
  end

  def test_miss_falls_back_and_a_later_match_can_resume_copying
    comparison = Ngram::Comparison.new
    comparison.round(0, COPY, DRAFT)
    comparison.result([100, 101, 102, 103, 104])
    assert comparison.lookup?
    comparison.round(5, COPY, nil)
    comparison.result([888])
    refute comparison.lookup?
    comparison.round(6, nil, DRAFT)
    comparison.result([1])
    refute comparison.lookup?
    comparison.round(22, COPY, DRAFT)
    comparison.result([100, 101, 102, 103])
    assert comparison.lookup?
  end

  def test_the_token_after_the_draft_can_make_copying_worthwhile
    [[103, true], [999, false]].each do |last, ahead|
      comparison = Ngram::Comparison.new
      comparison.round(0, nil, DRAFT)
      comparison.result([10, 11, 12, 13, 14, 15, 16])
      # DFlash2's rate becomes (7+4)/48: 5/20 exceeds it, 4/20 does not.
      comparison.round(7, COPY, DRAFT)
      comparison.result([100, 101, 102, last])
      assert_equal ahead, comparison.lookup?
    end
  end

  # Gives the draft it is told to, and counts what is taken of it.
  Fixed = Struct.new(:ids, :taken) do
    def draft(*) = [ids, [nil, *0...ids.size]]
    def accepted(count) = taken << count
  end

  def test_a_match_that_is_only_compared_does_not_start_tracking
    prefix = (1..16).to_a
    drafter = Ngram::Drafter.new(dflash2 = Fixed.new([100, 101, 102, 103], []))
    text = prefix + (100..160).to_a + prefix
    assert_equal dflash2.ids, drafter.draft(text[0...-1], text.last, 16, nil).first
    drafter.accepted(4)
    text += [100, 101, 102, 103, 999, 105, 106, 107]
    assert_equal dflash2.ids, drafter.draft(text[0...-1], text.last, 16, nil).first
    drafter.accepted(0)
    assert_equal [4, 0], dflash2.taken
  end

  # Always goes on with the next of the given tokens.
  class Target
    attr_reader :tokens, :widths
    def initialize(prompt, reply, log) = (@tokens, @text, @log, @widths = prompt.dup, prompt+reply+[0]*16, log, [])
    def position = @tokens.size

    def verify(ids, parents: nil)
      @log << :verify
      @widths << ids.size
      @ids = ids
      depths = [0]
      ids.each_index { |row| depths[row] = depths[parents ? parents[row] : row-1]+1 if row > 0 }
      depths.map { |depth| [@text[position+1+depth], 10.0, 0, -10.0].pack('L<eL<e') }
    end

    def commit(rows) = @tokens.concat(@ids.values_at(*rows))
  end

  # Proposes tokens that are never right. Its deferred features go with the
  # next lattice, or have to be flushed before the target's next run.
  class DFlash2
    def initialize(log) = @log = log
    def inject(*, defer:) = (@log << :features; @pending = true)
    def lattice(*) = (@log << :lattice; @pending = false; rows)
    def rest_lattice = rows
    def flush_injection = (@log << :flush if @pending; @pending = false)
    private def rows = ([*900...916]+[0.0]*256).pack('e*')*7
  end

  def decode(prompt, reply, engine, capacity = 1_000)
    target, dflash2 = Target.new(prompt, reply, log = []), DFlash2.new(log)
    dflash2.inject(defer: true)
    out = []
    drafter = engine.allocate.drafter(M::DFlash2::Drafter.new(dflash2, 1))
    M::Vocab.stub(:eog?, false) do
      M::MuseDFlash.decode(target, dflash2, nil, reply.first, reply.size, capacity, 16, M::Sampling.new(temperature: 0), 1, drafter: drafter) { |id| out << id }
    end
    assert_equal reply, out
    [target.widths, log]
  end

  def test_rounds
    prompt, reply = [*1..60, 90], [*1..40, 80, 81]
    widths, log = decode(prompt, reply, M)
    assert_equal reply.size-1, widths.size
    refute_includes log, :flush
    # Left to DFlash2 until sixteen tokens are the same, and for the round
    # that compares them: then 15 tokens and the next, and 7 and the next.
    widths, log = decode(prompt, reply, Ngram)
    assert_equal [16, 16], widths[16, 2]
    assert_equal 16, log.index(:flush).then { |i| log.first(i).count(:lattice) }
    assert_operator widths.size, :<=, 20
    # Without a lattice the features are taken before the target runs again.
    log.join(' ').scan(/features (.*?)verify/).flatten.each { |between| assert_includes ['lattice ', 'flush '], between }
  end

  # Twenty tokens: one that is wrong, and the right ones on another branch.
  class TooLong < M
    Long = Struct.new(:text) do
      def draft(tokens, *) = [[999]+text[tokens.size+1, 19], [nil, 0, 0, *2..19]]
      def accepted(*) = nil
    end
    singleton_class.attr_accessor :text
    def drafter(_) = Long.new(self.class.text)
  end

  def test_a_draft_that_is_too_long_is_cut
    prompt, reply = [*1..60, 90], (200...242).to_a
    TooLong.text = prompt+reply+[0]*32
    # With room for 16 rows, then for 8, then for no draft.
    widths, = decode(prompt, reply, TooLong, prompt.size+reply.size)
    assert_equal [16, 16, 8], widths.first(3)
    assert_equal [1], widths.drop(3).uniq
  end

  # A row of the target at a text position: the token expected there, with
  # another one that may be drawn instead.
  def sampled_row(expected, position)
    [expected.(position), 1.0, 9000+position%500, 0.0].pack('L<eL<e')
  end

  # The text of direct draws at a seed, from the given position, one per token.
  def draws(expected, sampling, seed, limit, position)
    seq = [sampling.sample(sampled_row(expected, position), seed, position)]
    seq << sampling.sample(sampled_row(expected, position += 1), seed, position) while seq.size < limit
    seq
  end

  # A target with two candidates at every position, so that a draft cannot
  # change which token the target draws.
  class SampledTarget
    attr_reader :tokens, :widths
    def initialize(prompt, expected, row)
      @tokens, @expected, @row, @widths = prompt.dup, expected, row, []
    end
    def position = @tokens.size
    def verify(ids, parents: nil)
      @widths << ids.size
      @ids = ids
      depths = [0]
      ids.each_index { |row| depths[row] = depths[parents ? parents[row] : row-1]+1 if row > 0 }
      depths.map { |depth| @row.(@expected, position+1+depth) }
    end
    def commit(rows) = @tokens.concat(@ids.values_at(*rows))
  end

  def sampled_decode(prompt, anchor, sampling, seed, engine, limit, expected)
    log = []
    target = SampledTarget.new(prompt, expected, method(:sampled_row))
    dflash2 = DFlash2.new(log)
    dflash2.inject(defer: true)
    out = []
    drafter = engine.allocate.drafter(M::DFlash2::Drafter.new(dflash2, seed))
    M::Vocab.stub(:eog?, false) do
      M::MuseDFlash.decode(target, dflash2, nil, anchor, limit, 1_000, 16, sampling, seed, drafter: drafter) { |id| out << id }
    end
    [out, target.widths, log]
  end

  # The draws stay exact through the drafter around DFlash2's, with the
  # context lookup used and with it left out.
  def test_draws_stay_exact_with_and_without_context_lookup
    prompt = [*1..16, 50, 51, *1..16]
    start = prompt.size
    expected = lambda do |p|
      p < start ? 1+p%16 : p == start ? 50 : p == start+1 ? 51 : 1+(p-start-2)%16
    end
    sampling = M::Sampling.new(temperature: 1.0, top_p: 1.0)
    limit = 24
    seed = 3
    want = draws(expected, sampling, seed, limit, start)
    assert_equal 50, want.first
    # Without the context lookup.
    out, widths, = sampled_decode(prompt, want.first, sampling, seed, M, limit, expected)
    assert_equal want, out
    assert_operator widths.size, :>, 1
    # With it, in rounds that the lookup drafts.
    out, widths, log = sampled_decode(prompt, want.first, sampling, seed, Ngram, limit, expected)
    assert_equal want, out
    assert_operator log.count(:lattice), :<, widths.size
  end
end
