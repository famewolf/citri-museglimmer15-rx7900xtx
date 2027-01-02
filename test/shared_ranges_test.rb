require 'minitest/autorun'
require 'minitest/mock'
require 'citri/engine/museglimmer15/rx7900xtx/shared_region'

class SharedRangesTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::RX7900XTX

  def test_saved_bytes_is_the_sum_minus_the_largest
    a, b, c = Object.new, Object.new, Object.new
    ranges = M::SharedRanges.new({ a => [0, 64], b => [0, 64], c => [0, 32] })
    assert_equal (64 + 64 + 32 - 64) * 4, ranges.saved_bytes
  end

  def test_one_arena_saves_nothing
    ranges = M::SharedRanges.new({ Object.new => [10, 42] })
    assert_equal 0, ranges.saved_bytes
  end

  Graph = Struct.new(:arena_bytes, :session_span, :head_span, :temporaries_base)
  PAGE = 64 * 1024 / 4 # words

  # Places the target's head and the drafter in a region, and returns the
  # region's size, where each went and what has a host image.
  def place(head, drafter)
    size, placed, kept = nil, {}, {}
    region = M::SharedRegion.new([], drafter, slots: true, head: head)
    lifetime = Object.new.tap { |l| def l.defer; end }
    M::Compute.stub(:region_alignment, PAGE*4) do
      M::Compute.stub(:create_region, ->(_, bytes) { size = bytes; :region }) do
        M::Compute.stub(:place_in_region, ->(ctx, _, offset, ranges) { placed[ctx] = [offset, ranges.unpack('Q*').each_slice(2).to_a]; 0 }) do
          M::Compute.stub(:keep_image, ->(ctx, ranges) { kept[ctx] = ranges.unpack('Q*').each_slice(2).to_a; 0 }) do
            {other: Graph.new(PAGE*4), head: head, drafter: drafter}.each do |ctx, graph|
              region.place(graph, ctx, lifetime)
              region.keep(graph, ctx)
            end
          end
        end
      end
    end
    [size, placed, kept]
  end

  # The target's head is bound to the drafter's, so that both leave together.
  def test_the_head_is_in_the_drafters_region
    page = PAGE*4
    head = Graph.new(5*page, nil, [PAGE, 4*PAGE])
    [[[2*PAGE, 4*PAGE], [5*PAGE, 8*PAGE], 3], [[6*PAGE, 8*PAGE], [PAGE, 4*PAGE], 1]].each do |session, span, offset|
      drafter = Graph.new(10*page, session, span)
      size, placed, kept = place(head, drafter)
      assert_equal 8*page, size
      assert_equal [offset*page, [[page, 3*page]]], placed[:head]
      assert_equal [:drafter, :head], placed.keys.sort
      assert_equal [[0, session[0]*4], [session[1]*4, 10*page-session[1]*4]], placed[:drafter].last
      # One host image has the head.
      assert_equal({drafter: placed[:drafter].last}, kept)
    end
  end

  def test_heads_of_different_sizes_are_refused
    assert_raises(RuntimeError) { place(Graph.new(0, nil, [0, PAGE]), Graph.new(40*PAGE, [0, PAGE], [PAGE, 3*PAGE])) }
  end
end
