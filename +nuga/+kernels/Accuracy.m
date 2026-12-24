classdef Accuracy
    %ACCURACY Compensated (error-free transformation) kernels (port of nuga.kernels.accuracy).
    %   Port of the C# SimilitudeAccuracy class. twoSum and twoProduct are elementwise;
    %   twoProduct uses Dekker's splitting, which is exact without an FMA instruction.

    methods (Static)
        function [s, e] = twoSum(a, b)
            %TWOSUM Error-free sum a + b = s + e (elementwise).
            [s, e] = nuga.kernels.Utils.twoSum(a, b);
        end

        function [p, e] = twoProduct(a, b)
            %TWOPRODUCT Error-free product a*b = p + e (elementwise, Dekker).
            [p, e] = nuga.kernels.Utils.twoProduct(a, b);
        end

        function s = compensatedDot(a, b)
            %COMPENSATEDDOT Dot2 (Ogita-Rump-Oishi): as if computed in twice the working precision.
            a = a(:); b = b(:);
            [p, pe] = nuga.kernels.Utils.twoProduct(a, b);
            s = nuga.kernels.Accuracy.csum(p, pe);
        end

        function x = applyVersorInPlace(x, normals, coNormals, normsSq, scale)
            %APPLYVERSORINPLACE Apply scale*H(n_1)*H(n_2)*...*H(n_k) to x (the last normal acts first).
            %   normals/coNormals are n x k; H(n) x = x - 2 <x, m> n / <n, m> with m the
            %   co-normal. Returns the mapped vector (MATLAB arrays are values).
            x = double(x(:));
            err = zeros(size(x));
            for r = numel(normsSq):-1:1
                x = x + err;
                err(:) = 0.0;
                d = nuga.kernels.Accuracy.compensatedDot(x, coNormals(:, r));
                if d == 0.0
                    continue;
                end
                tau = -2.0 * d / normsSq(r);
                [p, pe] = nuga.kernels.Utils.twoProduct(tau, normals(:, r));
                [s, se] = nuga.kernels.Utils.twoSum(x, p);
                x = s;
                err = pe + se;
            end
            if scale ~= 1.0
                x = (x + err) * scale;
            else
                x = x + err;
            end
        end

        function x = mapColumns(M, normals, coNormals, normsSq, scale)
            %MAPCOLUMNS Column-wise applyVersorInPlace.
            x = double(M);
            if size(x, 2) == 0 || isempty(normsSq)
                if scale ~= 1.0
                    x = x * scale;
                end
                return;
            end
            err = zeros(size(x));
            for r = numel(normsSq):-1:1
                x = x + err;
                err(:) = 0.0;
                [p, pe] = nuga.kernels.Utils.twoProduct(x, coNormals(:, r));
                dots = zeros(1, size(x, 2));
                for j = 1:size(x, 2)
                    dots(j) = nuga.kernels.Accuracy.csum(p(:, j), pe(:, j));
                end
                tau = -2.0 * dots / normsSq(r);
                [pp, ppe] = nuga.kernels.Utils.twoProduct(normals(:, r), tau);
                [s, se] = nuga.kernels.Utils.twoSum(x, pp);
                x = s;
                err = ppe + se;
            end
            x = x + err;
            if scale ~= 1.0
                x = x * scale;
            end
        end

        function s = csum(p, pe)
            %CSUM Compensated sum of the products p with their error terms pe.
            s = 0.0;
            comp = nuga.kernels.Utils.numpySum(pe);
            for k = 1:numel(p)
                v = p(k);
                t = s + v;
                bv = t - s;
                comp = comp + ((s - (t - bv)) + (v - bv));
                s = t;
            end
            s = s + comp;
        end

        function A = enforceSkewSymmetry(B)
            %ENFORCESKEWSYMMETRY Skew part 0.5*(B - B') with an exactly zero diagonal.
            A = 0.5 * (B - B.');
            A(1:size(A, 1) + 1:end) = 0.0;
        end

        function B = mapBivector(B, normals, coNormals, normsSq, scale)
            %MAPBIVECTOR s^2 * V*B*V' for the versor V, one rank-2 update per reflection (last normal first).
            B = nuga.kernels.Accuracy.enforceSkewSymmetry(double(B));
            for r = numel(normsSq):-1:1
                normal = normals(:, r);
                co = coNormals(:, r);
                c = -2.0 / normsSq(r);
                p = B * co;
                if ~any(p)
                    continue;
                end
                upd = p * normal.' - normal * p.';
                B = B + c * upd;
                U = triu(B, 1);
                B = U - U.';
            end
            s2 = scale * scale;
            if s2 ~= 1.0
                B = B * s2;
            end
        end
    end
end
