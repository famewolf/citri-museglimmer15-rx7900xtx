require 'minitest/autorun'
require 'minitest/mock'
$LOAD_PATH.unshift(File.expand_path('../lib', __dir__))
require 'citri/engine/museglimmer15/rx7900xtx/muse_prompt_cache'

# Positions that MusePromptCache passes to the draws, without a GPU.
class MusePromptCacheTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX

  # Records the seed and position of each draw and emits one token.
  class Sampling
    attr_reader :places

    def initialize = @places = []

    def sample(_row, seed, position)
      @places << [seed, position]
      7
    end

    def after_token(_) = self
  end

  # Just enough of the target for the plain decoding path.
  class Target
    attr_reader :batch, :widest

    def initialize
      @batch = 1
      @widest = 8
    end

    def step(id) = id
    def logits(_) = nil
  end

  def test_decode_draws_at_the_text_positions
    cache = M::MusePromptCache.allocate
    cache.instance_variable_set(:@target, Target.new)
    cache.instance_variable_set(:@released, false)
    cache.instance_variable_set(:@share_drafter, false)
    cache.instance_variable_set(:@drafter, nil)
    cache.define_singleton_method(:take_turns) {}
    sampling = Sampling.new
    ids = [1, 2, 3, 4, 5]
    out = []
    M::Vocab.stub(:eog?, false) do
      cache.send(:decode, ids, ids.size-1, 4, sampling, 9, nil) { |id| out << id }
    end
    assert_equal [7, 7, 7, 7], out
    assert_equal [[9, 5], [9, 6], [9, 7], [9, 8]], sampling.places
  end
end
