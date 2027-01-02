require 'delegate'
require_relative 'base'
require_relative 'compute'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # Device memory that the verifier groups' prefill workspaces and the
  # drafter's arena use in turn, when the card cannot hold both: what only
  # each group's prefill reads (MuseVerifierGraph#prefill_ranges) sits at
  # its own offset, and the drafter's whole arena over all of them. The verifier
  # restores its spans' parameters before it prefills, and the drafter its
  # arena (from a host image) before it decodes; ResidentDrafter keeps track.
  class SharedRegion
    # The bytes that sharing saves, the region (Compute::Region) and its
    # size, known once the first arena is placed.
    attr_reader :saved_bytes, :region, :bytes

    # The sparse page that the estimate assumes (RADV's on RDNA3 since Mesa
    # 26.2; 4 KiB before).
    PAGE = 64 * 1024

    # The device memory a shared region adds to the arenas' own, which then
    # exclude the groups' shared ranges: the region less those ranges.
    def self.extra_bytes(verifiers, drafter, page = PAGE)
      shared = verifiers.sum { |g| shared_ranges(g, page).sum(&:last) }
      [shared, (drafter.arena_bytes+page-1)/page*page].max - shared
    end

    # A group's byte ranges in the region: its prefill ranges, page-aligned.
    def self.shared_ranges(graph, page)
      graph.prefill_ranges.filter_map do |first, last|
        start, stop = (first*4+page-1)/page*page, last*4/page*page
        [start, stop-start] if stop > start
      end
    end

    # slots: whether the sessions' memory is in SessionSlots, not here. head:
    # the target's graph whose output head is the drafter's, here. It leaves and
    # comes back with the drafter, so the target must not run meanwhile.
    def initialize(verifiers, drafter, slots: false, head: nil)
      @verifiers, @drafter, @head = verifiers, drafter, head
      @drafter_ranges = [[0, drafter.arena_bytes]]
      if slots
        first, last = drafter.session_span.map { |word| word*4 }
        @drafter_ranges = [[0, first], [last, drafter.arena_bytes-last]].reject { |_, length| length.zero? }
      end
      verifiers.each(&:check_prefill_ranges)
    end

    # Before graph's upload: binds its part of the arena to the region.
    def place(graph, ctx, lifetime)
      raise ArgumentError, 'a shared region needs a lifetime' unless lifetime
      layout(ctx, lifetime) unless @region
      offset, ranges = @placements[graph]
      return unless ranges
      Compute.check(Compute.place_in_region(ctx, @region, offset, ranges.flatten.pack('Q*')))
    end

    # After graph's upload: the host image of what the other users overwrite.
    # The drafter's has the head.
    def keep(graph, ctx)
      return if graph.equal?(@head) || !@placements[graph]
      ranges = if graph.equal?(@drafter)
                 stop = (graph.temporaries_base || graph.arena_bytes/4)*4
                 @drafter_ranges.filter_map { |start, length| [start, [length, stop-start].min] if start < stop }
               else
                 graph.prefill_image_ranges
               end
      Compute.check(Compute.keep_image(ctx, ranges.flatten.pack('Q*')))
    end

    private

    def layout(ctx, lifetime)
      page = Compute.region_alignment(ctx)
      raise 'the GPU cannot bind memory sparsely' if page.zero?
      @placements = {}
      at = 0
      @verifiers.each do |g|
        ranges = self.class.shared_ranges(g, page)
        next if ranges.empty?
        g.shared_spans = g.prefill_ranges
        @placements[g] = [at, ranges]
        at += ranges.sum(&:last)
      end
      @placements[@drafter] = [0, @drafter_ranges]
      @placements[@head] = place_head if @head
      @saved_bytes = at
      @bytes = [at, (@drafter_ranges.sum(&:last)+page-1)/page*page].max
      region = @region = Compute.create_region(ctx, @bytes)
      lifetime.defer { Compute.free_region(region) }
    end

    # Where the drafter's output head is in the region, for the target's.
    def place_head
      (first, last), (target_first, target_last) = [@drafter, @head].map { |g| g.head_span.map { |word| word*4 } }
      raise 'the output heads differ in size' unless last-first == target_last-target_first
      at = 0
      @drafter_ranges.each do |start, length|
        return [at+first-start, [[target_first, last-first]]] if first >= start && last <= start+length
        at += length
      end
      raise "the drafter's output head is not in the region"
    end
  end

  # Memory that several arenas have in common: what is the same in all of them
  # (the output head, which the target and the drafter both read), or what they
  # need in turn (the temporaries of the layer groups, which run one after
  # another; a group's inputs and what is read after it lie outside).
  class SharedRanges
    # spans: by graph, words first...last of its arena, in whole pages.
    def initialize(spans)
      @spans = spans.compare_by_identity
      sizes = spans.values.map { |first, last| (last-first)*4 }
      @bytes = sizes.max
      @saved_bytes = sizes.sum - @bytes
    end

    attr_reader :saved_bytes

    def place(graph, ctx, lifetime)
      first, last = @spans[graph]
      return unless first
      raise ArgumentError, 'shared ranges need a lifetime' unless lifetime
      unless @region
        region = @region = Compute.create_region(ctx, @bytes)
        lifetime.defer { Compute.free_region(region) }
      end
      Compute.check(Compute.place_in_region(ctx, @region, 0, [first*4, (last-first)*4].pack('Q*')))
    end

    def keep(graph, ctx); end
  end

  # The memory of the sessions that the GPU holds: for each slot, an allocation
  # with the sessions' part (MuseGlimmer#session_span) of every graph's arena.
  # There is one slot at first; add makes more once the graphs are open. One
  # slot is in use, which means that the arenas are bound to its memory: what
  # the command buffers address stays the same. The target and the drafter keep
  # the rest of a session, in Ruby; they are the members.
  class SessionSlots
    def self.bytes(graphs) = graphs.sum { |g| spans(g).last }

    def self.spans(graph)
      first, last = graph.session_span || [0, 0]
      [first*4, (last-first)*4]
    end

    # The slots, the one in use and the bytes of each.
    attr_reader :count, :current, :bytes

    def initialize(graphs)
      @graphs, @count, @current = graphs, 1, 0
      @bytes = self.class.bytes(graphs)
      @members = []
    end

    def place(graph, ctx, lifetime)
      raise ArgumentError, 'session slots need a lifetime' unless lifetime
      start, length = self.class.spans(graph)
      return if length.zero?
      unless @region
        region = @region = Compute.create_region(ctx, @bytes)
        lifetime.defer { Compute.free_region(region) }
      end
      before = @graphs.take_while { |g| !g.equal?(graph) }
      Compute.check(Compute.place_in_region(ctx, @region, self.class.bytes(before), [start, length].pack('Q*')))
    end

    def keep(graph, ctx); end

    def join(member) = @members << member

    # Another slot; false when the GPU has no memory for it.
    def add
      return false unless Compute.add_region_memory(@region).zero?
      @count += 1
      true
    end

    def use(slot)
      return if slot == @current
      raise RangeError, "there is no session slot #{slot}" unless slot.between?(0, @count-1)
      @members.each { |member| member.leave_slot(@current) }
      Compute.check(Compute.select_region(@region, slot))
      @members.each { |member| member.enter_slot(slot) }
      @current = slot
    end
  end

  # amdgpu's count of the VRAM in use on the GPU at a PCI address, which
  # drops some time after memory is freed: before memory goes to another
  # user, wait until the count shows the freeing.
  class VRAMCounter
    # What the count may stay above the expected value by (the driver's
    # and other processes' allocations meanwhile).
    SLACK = 64 * 2**20
    TIMEOUT = 2.0
    attr_reader :address

    def initialize(address)
      @address = address
      path = "/sys/bus/pci/devices/#{address}/mem_info_vram_used"
      @path = path if address && File.readable?(path)
    end

    def used = @path ? File.read(@path).to_i : 0

    # Waits until the block accepts the count, or TIMEOUT.
    def wait
      return unless @path
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + TIMEOUT
      until yield(used)
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
          warn 'warning: freed GPU memory has not come back yet'
          return
        end
        sleep 0.005
      end
    end
  end

  # The drafter of a shared region, for the prompt cache: out of the region
  # while the target prefills or an image is encoded, back before decoding. Its
  # K/V rings are saved, unless they stay on the device (in SessionSlots).
  # deferred holds the positions first...last whose features wait in the
  # target's feature ring. A snapshot taken while they wait resets the
  # drafter on restore (the core documents this for intermediate segments).
  class ResidentDrafter < SimpleDelegator
    RESET = [[].freeze, :reset].freeze
    attr_accessor :deferred

    def initialize(draft, rings_stay: false)
      super(draft)
      @rings_stay = rings_stay
      @resident = true
      @saved = nil
      @deferred = nil
    end

    def resident? = @resident

    def snapshot(**slot)
      return __getobj__.snapshot(**slot) if @resident || @rings_stay
      return RESET if !@saved || (@deferred && @deferred.first < @deferred.last)
      @saved
    end

    # Moving the drafter out uses its staging too, so without rings that stay,
    # nothing may be left there.
    def begin_snapshot(**slot)
      return __getobj__.begin_snapshot(**slot) if @rings_stay
      saved = snapshot(**slot)
      -> { saved }
    end

    def rewind(snapshot, **slot)
      snapshot = nil if snapshot&.last == :reset
      @deferred = nil
      @resident || @rings_stay ? __getobj__.rewind(snapshot, **slot) : @saved = snapshot
    end

    def flush_injection
      __getobj__.flush_injection if @resident
    end

    # The rings at the deferred range's start no longer reach it.
    def forget_rings
      @saved = nil
    end

    def evict
      return unless @resident
      __getobj__.flush_injection
      @saved = __getobj__.snapshot unless @rings_stay
      @resident = false
    end

    def restore
      return if @resident
      __getobj__.restore_image
      __getobj__.rewind(@saved) unless @rings_stay
      @saved = nil
      @resident = true
    end
  end
end
