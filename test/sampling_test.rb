require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/rx7900xtx/sampling'

class SamplingTest < Minitest::Test
  def test_presets_and_precedence
    %w[off low high xhigh].each do |effort|
      settings = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(reasoning: effort)
      assert_equal effort == 'off' ? 0.8 : 0.95, settings.top_p
      assert_equal effort == 'off' ? 1.5 : 0, settings.presence_penalty
      assert_equal [20,0,1], [settings.top_k,settings.min_p,settings.repetition_penalty]
      assert_equal effort == 'off' ? 0.7 : 1.0, settings.temperature
      assert_equal settings.temperature, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(reasoning: effort, draft: true).temperature
    end
    assert_equal 0, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(reasoning: 'high', draft: true, temperature: 0).temperature
    settings = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(reasoning: 'off', temperature: 0.7, top_p: 0.9, presence_penalty: 0)
    assert_equal [0.7,0.9,false], [settings.temperature, settings.top_p, settings.penalties?]
  end

  def test_effort_updates_only_template_controls
    text = "First line\nSecond line\n"
    turn = "<|im_start|>user\n#{text}<|im_end|>\n"
    header = "<|im_start|>system\nReasoning effort is set to high."
    assistant = "<|im_start|>assistant\n<think>"
    high = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(reasoning: 'high')
    assert_equal header + "<|im_end|>\n" + turn + assistant, high.format_prompt(text)
    formatted = header + "\n\nTool definitions<|im_end|>\n" + turn + assistant
    off = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(reasoning: 'off')
    assert_equal formatted.sub('high.', 'off.') + '</think>', off.format_prompt(formatted)
    assert_equal formatted, high.format_prompt(off.format_prompt(formatted))
    assert_same formatted, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new.format_prompt(formatted)
  end

  def test_plain_input_is_a_chat_turn_by_default
    text = "hello\n"
    sampling = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.for_prompt(text)
    expected = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" \
               "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>"
    assert_equal expected, sampling.format_prompt(text)
    assert_equal [0.95, 0.0], [sampling.top_p, sampling.presence_penalty]
    off = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.for_prompt(text, reasoning: 'off')
    assert_equal expected.sub('high.', 'off.') + '</think>', off.format_prompt(text)
    assert_same expected, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.for_prompt(expected).format_prompt(expected)
    assert_same text, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.for_prompt(text, raw_prompt: true).format_prompt(text)
    assert_raises(ArgumentError) { Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.for_prompt(text, reasoning: 'high', raw_prompt: true) }
  end

  def test_min_p_and_nucleus_filter_the_target_and_renormalize
    row = [12,0.0,13,Math.log(0.5),14,Math.log(0.1)].pack('L<e'*3)
    [ {min_p: 0.25}, {top_p: 0.8} ].each do |filter|
      settings = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(temperature: 1, **filter)
      p = settings.target(row)
      assert_equal [12,13], p.keys
      assert_in_delta 2.0/3, p.fetch(12), 1e-6
      assert_in_delta 1, p.values.sum, 1e-6
    end
    assert_equal({12=>1.0}, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(temperature: 1, min_p: 1).target(row))
  end

  # Draws of a row with many seeds and positions follow its probabilities, and
  # those of neighboring positions do not depend on each other.
  def test_draws_follow_the_target
    ids = [7, 200_000, 31, 5, 90, 11]
    row = ids.zip([2.0, 1.5, 1.0, 0.0, -1.0, -8.0]).flatten.pack('L<e'*6)
    settings = Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(temperature: 0.8, top_p: 0.99, top_k: 6)
    p = settings.target(row)
    assert_equal ids.first(5), p.keys
    n = 40_000
    [->(i) { [i, 1000] }, ->(i) { [3, i] }, ->(i) { [-i & 2**64-1, 2*i] }].each do |place|
      draws = Array.new(n) { |i| settings.sample(row, *place.(i)) }
      counts = draws.tally
      # 4 and 24 degrees of freedom: 18.5 and 51 are passed once in a thousand.
      assert_operator p.sum { |id, q| (counts.fetch(id, 0)-n*q)**2/(n*q) }, :<, 18.5
      pairs = draws.each_slice(2).tally
      chi = p.keys.product(p.keys).sum { |a, b| e = n/2*p[a]*p[b]; (pairs.fetch([a, b], 0)-e)**2/e }
      assert_operator chi, :<, 51
    end
    assert_equal 7, Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(temperature: 0).sample(row, 1, 1)
  end

  def test_invalid_arguments
    [{reasoning: 'medium'}, {temperature: -1}, {reasoning_temperature: -0.1},
     {reasoning_temperature: Float::NAN}, {top_k: 65}, {top_p: 0},
     {min_p: 1.1}, {presence_penalty: Float::NAN}, {repetition_penalty: 0}].each do |args|
      assert_raises(ArgumentError) { Citri::Engine::MuseGlimmer15::RX7900XTX::Sampling.new(**args) }
    end
  end
end
