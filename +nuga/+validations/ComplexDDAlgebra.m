classdef ComplexDDAlgebra
    %COMPLEXDDALGEBRA Products, powers, rank/nullspace and trace of inverse on complex DD matrices (port of harness.ComplexDDAlgebra).
    %   Matrices are plain sym matrices (Python: object arrays of mpc). Rank decisions follow
    %   Python exactly (complete pivoting, the same thresholds); the eliminations and the back
    %   substitution are written on whole rows/blocks (one symbolic call each), which changes
    %   only the rounding at the 1e-33 level.

    methods (Static)
        function out = shifted(a, shift)
            %SHIFTED A - shift*I as a sym matrix (a is a DDMatrix, shift a DD scalar).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = a.Rows;
            out = a.A - shift * sym(eye(n));
        end

        function c = multiply(a, b)
            %MULTIPLY a*b.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            c = a * b;
        end

        function r = power(a, m)
            %POWER a^m by repeated products (a itself for m <= 1, as Python).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            r = a;
            for k = 2:m
                r = r * a;
            end
        end

        function [rank, nullspace, ambiguous] = rankAndNullspace(matrix)
            %RANKANDNULLSPACE Rank and nullspace by complete-pivot Gaussian elimination.
            %   Pivots above 1e-20*|A|_F are kept; a pivot between 1e-26 and 1e-12 of |A|_F marks
            %   the decision as ambiguous. nullspace is m x (m - rank) (sym), one null vector per
            %   column, in Python's order.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            keep = 1e-20;
            ambiguousLow = 1e-26;
            ambiguousHigh = 1e-12;
            [n, m] = size(matrix);
            a = matrix;
            columns = 1:m;
            scale = nuga.validations.ComplexDDAlgebra.frobenius(a);
            rank = 0;
            ambiguous = false;
            if scale > 0.0
                for k = 1:min(n, m)
                    block = a(k:n, k:m);
                    v = double(real(block).^2 + imag(block).^2);
                    vt = v.';                      % row-major scan, as Python's i-then-j loops
                    vt(isnan(vt)) = -Inf;
                    [best, idx] = max(vt(:));
                    if isempty(best) || best == -Inf
                        best = -1.0;
                        pr = k;
                        pc = k;
                    else
                        [jj, ii] = ind2sub(size(vt), idx);
                        pr = k + ii - 1;
                        pc = k + jj - 1;
                    end
                    relative = sqrt(max(best, 0.0)) / scale;
                    if ambiguousLow < relative && relative < ambiguousHigh
                        ambiguous = true;
                    end
                    if ~(relative > keep)
                        break;
                    end
                    if pr ~= k
                        a([k, pr], :) = a([pr, k], :);
                    end
                    if pc ~= k
                        a(:, [k, pc]) = a(:, [pc, k]);
                        columns([k, pc]) = columns([pc, k]);
                    end
                    if k < n
                        f = a(k + 1:n, k) / a(k, k);
                        a(k + 1:n, k:m) = a(k + 1:n, k:m) - f * a(k, k:m);
                    end
                    rank = rank + 1;
                end
            end
            free = m - rank;
            if free == 0
                nullspace = sym(zeros(m, 0));
                return;
            end
            x = sym(zeros(m, free));
            x(rank + 1:m, :) = sym(eye(free));
            if rank > 0
                r = triu(a(1:rank, 1:rank));
                x(1:rank, :) = -(r \ a(1:rank, rank + 1:m));
            end
            nullspace = sym(zeros(m, free));
            nullspace(columns, :) = x;
        end

        function [singular, trace] = traceOfInverse(matrix)
            %TRACEOFINVERSE tr(A^-1); [true, 0] when A is singular.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            try
                x = nuga.validations.DDMatrix.checkedCall(@() inv(matrix));
            catch ME
                if strcmp(ME.identifier, 'nuga:ZeroDivisionError')
                    singular = true;
                    trace = sym(0);
                    return;
                end
                rethrow(ME);
            end
            singular = false;
            trace = sum(diag(x));
        end
    end

    methods (Static, Hidden)
        function f = frobenius(a)
            %FROBENIUS |A|_F as a double.
            if isempty(a)
                f = 0.0;
                return;
            end
            v = a(:);
            f = double(sqrt(sum(real(v).^2 + imag(v).^2)));
        end
    end
end
