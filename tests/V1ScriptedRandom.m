classdef V1ScriptedRandom < nuga.validations.CsRandom
    %V1SCRIPTEDRANDOM CsRandom over a fixed sequence of doubles (mirror of ScriptedRandom in gen_validations_v1.py).
    %   nextDouble returns Sequence(Position + 1) cyclically; next(k) = floor(u*k); shuffled is the
    %   stable sort order of fresh draws; realVector / realMatrix map u to 2u - 1, the matrix filled
    %   column by column. orthogonalMatrix is inherited (it calls realMatrix). Position counts the
    %   draws, so the number of draws a check consumes can be compared with Python's.

    properties
        Sequence    % column of doubles in [0, 1)
        Position    % number of draws so far (0-based index of the next draw)
    end

    methods
        function obj = V1ScriptedRandom(sequence, offset)
            %V1SCRIPTEDRANDOM V1ScriptedRandom(sequence, offset): start at draw offset (default 0).
            obj@nuga.validations.CsRandom(7);
            obj.Sequence = sequence(:);
            if nargin < 2
                offset = 0;
            end
            obj.Position = double(offset);
        end

        function x = nextDouble(obj)
            %NEXTDOUBLE The next value of the sequence.
            x = obj.Sequence(mod(obj.Position, numel(obj.Sequence)) + 1);
            obj.Position = obj.Position + 1;
        end

        function k = next(obj, upper)
            %NEXT floor(u * upper); floor(u * (2^31 - 1)) without argument; 0 (no draw) when upper <= 0.
            if nargin < 2 || isempty(upper)
                k = floor(obj.nextDouble() * (2^31 - 1));
            elseif upper <= 0
                k = 0;
            else
                k = floor(obj.nextDouble() * double(upper));
            end
        end

        function k = nextIn(obj, lower, upper)
            %NEXTIN lower + floor(u * (upper - lower)); lower (no draw) when the range is empty.
            if upper <= lower
                k = double(lower);
            else
                k = double(lower) + floor(obj.nextDouble() * double(upper - lower));
            end
        end

        function items = shuffled(obj, items)
            %SHUFFLED Items in the stable sort order of one fresh draw per item.
            u = zeros(1, numel(items));
            for i = 1:numel(items)
                u(i) = obj.nextDouble();
            end
            [~, order] = sort(u);
            items = items(order);
        end

        function v = realVector(obj, n)
            %REALVECTOR n x 1 column of 2u - 1.
            v = zeros(n, 1);
            for i = 1:n
                v(i) = 2 * obj.nextDouble() - 1;
            end
        end

        function m = realMatrix(obj, rows, cols)
            %REALMATRIX rows x cols matrix of 2u - 1, filled column by column.
            m = zeros(rows, cols);
            for j = 1:cols
                for i = 1:rows
                    m(i, j) = 2 * obj.nextDouble() - 1;
                end
            end
        end
    end
end
