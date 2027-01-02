require 'citri/engine/museglimmer15/rx7900xtx'

class Citri::Engine::MuseGlimmer15::RX7900XTX
  # This engine with another drafter around DFlash2's: when the text repeats an
  # earlier part of the conversation, as in returning a file after a small
  # edit, it goes on with what followed there. Run it with
  #
  #   citri --engine MuseGlimmer15/RX7900XTX/ContextNgram --listen
  class ContextNgram < self
    require_relative 'contextngram/lookup'
    require_relative 'contextngram/comparison'

    def drafter(dflash2) = Drafter.new(super)

    # One for each reply: the lookup's tokens in the rounds where it has any and
    # they have been worth more, else DFlash2's draft. See DFlash2::Drafter for
    # the two methods.
    class Drafter
      def initialize(dflash2)
        @dflash2 = dflash2
        @lookup = Lookup.new
        @comparison = Comparison.new
        @seen = 0
      end

      def draft(tokens, anchor, width, sampling)
        added = tokens[@seen..] << anchor
        @comparison.result(added) if @seen > 0
        @lookup.add(added)
        @seen = tokens.size+1

        found = @lookup.propose(width-1)
        @used = found && @comparison.lookup? ? @lookup : @dflash2
        if @used == @lookup
          ids, parents = found, [nil, *0...found.size] # each token follows the one before
        else
          ids, parents = @dflash2.draft(tokens, anchor, width, sampling)
        end
        @comparison.round(tokens.size, found, (ids if @used == @dflash2))
        [ids, parents]
      end

      def accepted(count) = @used.accepted(count)
    end
  end
end
