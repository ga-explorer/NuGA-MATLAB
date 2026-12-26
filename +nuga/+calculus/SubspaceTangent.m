classdef (InferiorClasses = {?nuga.calculus.ScalarJet, ?nuga.calculus.VectorTangent, ?nuga.GrassmannSubspace, ?nuga.QuadraticSubspace, ...
        ?nuga.EuclideanSubspace, ?nuga.CanonicalSubspace, ?nuga.SylvesterSubspace, ?nuga.WittSubspace}) SubspaceTangent < nuga.calculus.Tangent
    %SUBSPACETANGENT A blade w q_1 ^ ... ^ q_k and its rates.
    %   WeightRates holds the relative rates rho of the weight, and the pages of BasisRates are the n x k matrices N with
    %   Q' N = 0. nuga.calculus.QuadraticSubspaceRate describes both. The methods have the names of nuga.QuadraticSubspace.
    %
    %   A product whose value is the zero blade has no direction, and then no derivative either, which is an error.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     x = nuga.calculus.VectorTangent(s, [1; 0; 0], [0; 0; 1]);
    %     a = nuga.calculus.SubspaceTangent.fromVectors({x, [0; 2; 0]});    % x ^ 2 e2
    %     a.derivative()
    %
    %   See also nuga.calculus.Geodesics, nuga.calculus.SpaceOperators, nuga.QuadraticSubspace.

    properties (SetAccess = private)
        Value         % the blade
        WeightRates   % 1 x p, w'/w for each direction
        BasisRates    % n x k x p
    end

    properties (Dependent)
        Space            % the space
        DirectionCount   % p
        Grade            % k
        Weight           % the weight as a ScalarJet; its sign depends on the orientation of the stored basis
    end

    methods
        function obj = SubspaceTangent(subspace, weightRates, basisRates)
            %SUBSPACETANGENT SubspaceTangent(blade, weightRates, basisRates); see also fromVectors.
            basisRates = nuga.calculus.Tangent.asPages(basisRates);
            [n, k] = size(subspace.BasisMatrix);
            if size(basisRates, 1) ~= n || size(basisRates, 2) ~= k
                error('nuga:ValueError', 'Each basis rate needs the size of the basis matrix.');
            end
            if numel(weightRates) ~= size(basisRates, 3)
                error('nuga:ValueError', 'The weight and the basis have rates for different numbers of directions.');
            end
            obj.Value = subspace;
            obj.WeightRates = reshape(double(weightRates), 1, []);
            obj.BasisRates = basisRates;
        end

        function s = get.Space(obj), s = obj.Value.BaseSpace; end
        function p = get.DirectionCount(obj), p = numel(obj.WeightRates); end
        function k = get.Grade(obj), k = obj.Value.Grade; end
        function w = get.Weight(obj), w = nuga.calculus.Tangent.jet(obj.Value.Weight, obj.Value.Weight * obj.WeightRates); end

        function r = derivative(obj, k)
            %DERIVATIVE The nuga.calculus.QuadraticSubspaceRate along direction k (default 1).
            if nargin < 2, k = 1; end
            r = nuga.calculus.QuadraticSubspaceRate(obj.Value);
            r = r.with(obj.WeightRates(k), obj.BasisRates(:, :, k));
        end

        % ------------------------------------------------------------- weights and norms

        function b = mtimes(a, s)
            %MTIMES The product with a number or a ScalarJet.
            if ~isa(a, 'nuga.calculus.SubspaceTangent'), [a, s] = deal(s, a); end
            [v, d] = nuga.calculus.Tangent.split(s, a.DirectionCount);
            b = a.with(a.Value * v, a.WeightRates + nuga.calculus.SubspaceTangent.relative(v, d));
        end

        function b = mrdivide(a, s), b = a * (1 / s); end
        function b = uminus(a), b = a.with(-a.Value, a.WeightRates); end

        function b = withWeight(a, w)
            %WITHWEIGHT The blade with the weight w, a number or a ScalarJet.
            [v, d] = nuga.calculus.Tangent.split(w, a.DirectionCount);
            b = a.with(a.Value.withWeight(v), nuga.calculus.SubspaceTangent.relative(v, d));
        end

        function b = gaReverse(a, s)
            %GAREVERSE The reverse, times s (default 1).
            if nargin < 2, s = 1; end
            b = a.with(a.Value.gaReverse(), a.WeightRates) * s;
        end

        function b = gaGradeInvolution(a, s)
            %GAGRADEINVOLUTION The grade involution, times s (default 1).
            if nargin < 2, s = 1; end
            b = a.with(a.Value.gaGradeInvolution(), a.WeightRates) * s;
        end

        function b = gaCliffordConjugate(a, s)
            %GACLIFFORDCONJUGATE The Clifford conjugate, times s (default 1).
            if nargin < 2, s = 1; end
            b = a.with(a.Value.gaCliffordConjugate(), a.WeightRates) * s;
        end

        function b = gaInverse(a, s)
            %GAINVERSE The inverse, times s (default 1).
            if nargin < 2, s = 1; end
            value = a.Value.gaInverse();
            rho = -a.WeightRates;
            if a.Grade > 0   % the relative rate of the squared magnitude is 2 rho + 2 tr(G^-1 Q'M N)
                Q = a.Value.BasisMatrix;
                Mq = a.Space.getMetricMatrix() * Q;
                G = inv(Q.' * Mq);
                rho = rho - nuga.calculus.MatrixFunctions.numbers( ...
                    @(n) 2 * nuga.calculus.MatrixFunctions.traceOfProduct(G, Mq.' * n), a.BasisRates);
            end
            b = a.with(value, rho) * s;
        end

        function s = innerProduct(a, b)
            %INNERPRODUCT The scalar product of the blades, with the sign of nuga.QuadraticSubspace.innerProduct.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            if a.Grade ~= b.Grade, s = nuga.calculus.Tangent.jet(0, zeros(1, a.DirectionCount)); return; end
            [K, dK] = a.crossGram(b);
            [A, d] = nuga.calculus.MatrixFunctions.adjugateAndDeterminant(K);
            w = a.Value.Weight * b.Value.Weight * nuga.calculus.SubspaceTangent.reverseSign(a.Grade);
            rates = (a.WeightRates + b.WeightRates) * d + ...
                nuga.calculus.MatrixFunctions.numbers(@(x) nuga.calculus.MatrixFunctions.traceOfProduct(A, x), dK);
            s = nuga.calculus.Tangent.jet(a.Value.innerProduct(b.Value), w * rates);
        end

        function s = magnitudeSquared(a)
            %MAGNITUDESQUARED The scalar product with the reverse.
            q = a.innerProduct(a);
            s = nuga.calculus.Tangent.jet(a.Value.magnitudeSquared(), nuga.calculus.SubspaceTangent.reverseSign(a.Grade) * q.Coefficients(2:end));
        end

        function s = squared(a)
            %SQUARED The scalar product with itself.
            q = a.innerProduct(a);
            s = nuga.calculus.Tangent.jet(a.Value.squared(), q.Coefficients(2:end));
        end

        function s = magnitude(a), s = sqrt(abs(a.magnitudeSquared())); end
        function b = divideByMagnitude(a), b = a / a.magnitude(); end

        % ------------------------------------------------------------------- conversions

        function v = toVector(a)
            %TOVECTOR The vector of a blade of grade 1.
            v = a.Value.toVector();
            N = reshape(a.BasisRates(:, 1, :), numel(v), []);
            v = nuga.calculus.VectorTangent(a.Space, v, v * a.WeightRates + a.Value.Weight * N);
        end

        function s = toScalar(a)
            %TOSCALAR The number of a blade of grade 0.
            if a.Grade ~= 0, error('nuga:ValueError', 'The blade is not a scalar.'); end
            s = a.Weight;
        end

        function b = toBivector(a)
            %TOBIVECTOR The bivector of a blade of grade 2.
            space = a.Space;
            b = space.bivectorFromSubspace(a.Value);
            if isnumeric(b), b = space.bivector(b); end
            C = b.CoefficientsMatrix; Q = a.Value.BasisMatrix; w = a.Value.Weight;
            R = nuga.calculus.MatrixFunctions.pages(@(n) w * nuga.calculus.MatrixFunctions.twiceSkew( ...
                n(:, 1) * Q(:, 2).' + Q(:, 1) * n(:, 2).'), a.BasisRates);
            b = nuga.calculus.BivectorTangent(b, R + nuga.calculus.MatrixFunctions.byNumbers(C, a.WeightRates));
        end

        % ---------------------------------------------------------------------- products

        function c = gaOp(a, b)
            %GAOP The outer product with a blade or a vector.
            [a, b] = nuga.calculus.SubspaceTangent.blades(a, b);
            value = a.Value.gaOp(b.Value);
            rho = a.WeightRates + b.WeightRates;
            if a.Grade == 0
                c = b.with(value, rho);
            elseif b.Grade == 0
                c = a.with(value, rho);
            elseif a.Grade + b.Grade > a.Space.Dimensions
                c = a.constant(value);
            else
                c = nuga.calculus.SubspaceTangent.fromFrame(value, a.Value.Weight * b.Value.Weight, [a.Value.BasisMatrix, b.Value.BasisMatrix], ...
                    [a.BasisRates, b.BasisRates], rho);
            end
        end

        function c = outerProduct(a, b), c = gaOp(a, b); end

        function c = leftContraction(a, b)
            %LEFTCONTRACTION The left contraction of a onto b.
            [a, b] = nuga.calculus.SubspaceTangent.blades(a, b);
            c = nuga.calculus.SubspaceTangent.contraction(a, b, a.Value.leftContraction(b.Value));
        end

        function c = rightContraction(a, b)
            %RIGHTCONTRACTION The right contraction of a by b.
            [a, b] = nuga.calculus.SubspaceTangent.blades(a, b);
            c = nuga.calculus.SubspaceTangent.contraction(b, a, a.Value.rightContraction(b.Value));
        end

        function c = symmetricInnerProduct(a, b)
            %SYMMETRICINNERPRODUCT The contraction of the blade of the larger grade.
            [a, b] = nuga.calculus.SubspaceTangent.blades(a, b);
            if a.Grade <= b.Grade, c = a.leftContraction(b); else, c = a.rightContraction(b); end
        end

        function c = gaLcp(a, b), c = leftContraction(a, b); end
        function c = gaRcp(a, b), c = rightContraction(a, b); end
        function c = gaFdp(a, b), c = symmetricInnerProduct(a, b); end
        function c = gaSp(a, b), c = innerProduct(a, b); end

        function c = vectorLeftContraction(a, v)
            %VECTORLEFTCONTRACTION The left contraction of the vector v onto the blade.
            if a.Grade == 0, c = a.zeroScalar(); return; end
            v = a.constant(v);
            x = v.toSubspace();
            c = x.leftContraction(a);
            c = c.rebase(a.Value.vectorLeftContraction(v.Value));
        end

        function c = vectorRightContraction(a, v)
            %VECTORRIGHTCONTRACTION The right contraction of the blade by the vector v.
            if a.Grade == 0, c = a.zeroScalar(); return; end
            v = a.constant(v);
            c = a.rightContraction(v.toSubspace());
            c = c.rebase(a.Value.vectorRightContraction(v.Value));
        end

        % ------------------------------------------------------------------------- duals

        function b = gaUndual(a, s)
            %GAUNDUAL The undual, times s (default 1).
            if nargin < 2, s = 1; end
            [Q, N, rho] = a.metricImage();
            b = nuga.calculus.SubspaceTangent.hodge(a.Value.gaUndual(), Q, N, rho) * s;
        end

        function b = gaDual(a, s)
            %GADUAL The dual, times s (default 1).
            if nargin < 2, s = 1; end
            [Q, N, rho] = a.metricImage();
            b = nuga.calculus.SubspaceTangent.hodge(a.Value.gaDual(), Q, N, rho) * s;
        end

        function b = hodgeDual(a, s)
            %HODGEDUAL The dual in the Euclidean metric of the coordinates, times s (default 1).
            if nargin < 2, s = 1; end
            b = nuga.calculus.SubspaceTangent.hodge(a.Value.hodgeDual(), a.Value.BasisMatrix, a.BasisRates, a.WeightRates) * s;
        end

        function b = hodgeUndual(a, s)
            %HODGEUNDUAL The inverse of hodgeDual, times s (default 1).
            if nargin < 2, s = 1; end
            b = nuga.calculus.SubspaceTangent.hodge(a.Value.hodgeUndual(), a.Value.BasisMatrix, a.BasisRates, a.WeightRates) * s;
        end

        function b = complement(a, w)
            %COMPLEMENT The orthogonal complement with the weight w (default 1).
            if nargin < 2, w = 1; end
            [Q, N] = a.metricImage();
            b = nuga.calculus.SubspaceTangent.hodge(a.Value.complement(), Q, N, zeros(1, a.DirectionCount)) * w;
        end

        % --------------------------------------------------------- maps and projections

        function b = mapUsing(a, m)
            %MAPUSING The image under a matrix or a similitude.
            if isnumeric(m)
                b = nuga.calculus.SubspaceTangent.fromFrame(a.Value.mapUsing(m), a.Value.Weight, m * a.Value.BasisMatrix, ...
                    nuga.calculus.MatrixFunctions.pages(@(n) m * n, a.BasisRates), a.WeightRates);
            else
                f = a.constant(m);
                b = f.mapSubspace(a);
            end
        end

        function y = projectVector(a, x)
            %PROJECTVECTOR The metric projection of a vector onto the blade.
            x = a.constant(x);
            n = numel(x.Value);
            [~, dy] = a.projectColumns(x.Value, reshape(x.Rates, n, 1, []));
            y = nuga.calculus.VectorTangent(x.Space, a.Value.projectVector(x.Value), reshape(dy, n, []));
        end

        function y = rejectVector(a, x), y = a.constant(x) - a.projectVector(x); end
        function y = reflectVector(a, x), y = a.projectVector(x) * 2 - a.constant(x); end

        function c = projectSubspace(a, b)
            %PROJECTSUBSPACE The projection of the blade b onto this blade.
            b = a.constant(b);
            c = a.mapBasis(b, a.Value.projectSubspace(b.Value), 1, 0);
        end

        function c = rejectSubspace(a, b)
            %REJECTSUBSPACE The rejection of the blade b from this blade.
            b = a.constant(b);
            c = a.mapBasis(b, a.Value.rejectSubspace(b.Value), -1, 1);
        end

        function c = reflectSubspace(a, b)
            %REFLECTSUBSPACE The reflection of the blade b in this blade.
            b = a.constant(b);
            c = a.mapBasis(b, a.Value.reflectSubspace(b.Value), 2, -1);
        end

        function c = reflectInSubspace(b, mirror)
            %REFLECTINSUBSPACE The reflection of this blade in the blade mirror.
            mirror = b.constant(mirror);
            c = mirror.reflectSubspace(b);
        end

        function c = opnsReflectInOpnsSubspace(b, mirror), c = b.reflectInSubspace(mirror); end
        function c = opnsReflectInIpnsSubspace(b, mirror), c = b.reflectInSubspace(mirror) * (-1) ^ b.Grade; end

        function c = ipnsReflectInOpnsSubspace(b, mirror)
            %IPNSREFLECTINOPNSSUBSPACE The reflection of an IPNS blade in an OPNS blade.
            c = b.reflectInSubspace(mirror) * (-1) ^ (mirror.Grade + b.Space.Dimensions);
        end

        function c = ipnsReflectInIpnsSubspace(b, mirror), c = b.reflectInSubspace(mirror) * (-1) ^ (mirror.Grade + b.Grade); end

        function b = reflectInHyperPlane(a, normal)
            %REFLECTINHYPERPLANE The reflection in the hyperplane with the given normal.
            v = a.constant(normal);
            b = a.subtractNormal(v, 2, a.Value.reflectInHyperPlane(v.Value));
        end

        function b = projectOnHyperPlane(a, normal)
            %PROJECTONHYPERPLANE The projection onto the hyperplane with the given normal.
            v = a.constant(normal);
            b = a.subtractNormal(v, 1, a.Value.projectOnHyperPlane(v.Value));
        end

        % --------------------------------------------------- addition, join and meet

        function c = plus(a, b)
            %PLUS The sum of two blades of the same grade.
            %   The sum of two blades is a blade for the grades 0, 1, n-1 and n. For the other grades both blades must have the
            %   same span, and must keep it.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            c = nuga.calculus.SubspaceTangent.combine(a, b, 1);
        end

        function c = minus(a, b)
            %MINUS The difference of two blades of the same grade; see plus.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            c = nuga.calculus.SubspaceTangent.combine(a, b, -1);
        end

        function c = join(a, b)
            %JOIN The span of two blades with the weight 1. Its dimension must stay the same along the directions.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            value = a.Value.join(b.Value);
            rho = zeros(1, a.DirectionCount);
            if b.Grade == 0
                c = a.with(value, rho);
            elseif a.Grade == 0
                c = b.with(value, rho);
            else
                c = nuga.calculus.SubspaceTangent(value, rho, nuga.calculus.SubspaceTangent.spanRates(value.BasisMatrix, ...
                    {a.Value.BasisMatrix, b.Value.BasisMatrix}, {a.BasisRates, b.BasisRates}));
            end
        end

        function c = meet(a, b)
            %MEET The intersection of two blades with the weight 1. Its dimension must stay the same along the directions.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            value = a.Value.meet(b.Value);
            Q = value.BasisMatrix;
            V = nuga.calculus.MatrixFunctions.complementBasis(Q);
            if isempty(Q) || isempty(V), c = a.constant(value); return; end
            % The complement of the meet is the join of the complements.
            list = {a, b}; rests = cell(1, 2); rates = cell(1, 2);
            for i = 1:2
                P = list{i}.Value.BasisMatrix;
                R = nuga.calculus.MatrixFunctions.complementBasis(P);
                rests{i} = R;
                rates{i} = nuga.calculus.MatrixFunctions.pages(@(n) -P * (n.' * R), list{i}.BasisRates);
            end
            dV = nuga.calculus.SubspaceTangent.spanRates(V, rests, rates);
            c = nuga.calculus.SubspaceTangent(value, zeros(1, a.DirectionCount), nuga.calculus.MatrixFunctions.pages(@(d) -V * (d.' * Q), dV));
        end

        % ------------------------------------------------------- angles and geodesics

        function out = getPrincipalAngles(a, b)
            %GETPRINCIPALANGLES The metric principal angles, a cell array of ScalarJets in the order of the method for blades.
            %   An angle has a derivative only where it is different from the others, from zero and from a right angle. Zero
            %   angles that every pair of subspaces of these dimensions has keep the rate zero.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            values = a.Value.getPrincipalAngles(b.Value);
            out = cell(size(values));
            if a.Grade == 0 || b.Grade == 0
                for i = 1:numel(out), out{i} = nuga.calculus.Tangent.jet(values(i), zeros(1, a.DirectionCount)); end
                return;
            end
            fixed = max(0, a.Grade + b.Grade - a.Space.Dimensions);
            [x, y] = nuga.calculus.SubspaceTangent.euclideanPair(a, b);
            Qx = x.Value.BasisMatrix; Qy = y.Value.BasisMatrix;
            [U, S, V] = svd(Qx.' * Qy, 'econ');
            s = diag(S);
            [sorted, order] = sort(values(:));   % from the smallest angle to the largest
            for i = 1:numel(order)
                if i <= fixed
                    out{order(i)} = nuga.calculus.Tangent.jet(sorted(i), zeros(1, a.DirectionCount));
                    continue;
                end
                u = U(:, i); v = V(:, i);
                p = Qx * u; q = Qy * v;
                e = q - Qx * (Qx.' * q); g = p - Qy * (Qy.' * p);
                others = sorted(max(1, i - 1):min(numel(order), i + 1));
                if norm(e) <= 1e-10 || s(i) <= 1e-10 || sum(abs(others - sorted(i)) <= 1e-10) > 1
                    error('nuga:ValueError', 'A principal angle has no derivative at zero, at a right angle, or where two angles coincide.');
                end
                out{order(i)} = nuga.calculus.Tangent.jet(sorted(i), nuga.calculus.MatrixFunctions.numbers( ...
                    @(nx, ny) -(e.' * nx * u / norm(e) + g.' * ny * v / norm(g)), x.BasisRates, y.BasisRates));
            end
        end

        function s = getGeodesicDistance(a, b)
            %GETGEODESICDISTANCE The root of the mean square of the principal angles.
            %   Equal angles and zero angles cause no problem. It is an error where the distance is zero or an angle is a right angle.
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            d = a.Value.getGeodesicDistance(b.Value);
            if a.Grade == 0 || b.Grade == 0, s = nuga.calculus.Tangent.jet(d, zeros(1, a.DirectionCount)); return; end
            [x, y] = nuga.calculus.SubspaceTangent.euclideanPair(a, b);
            s = nuga.calculus.Tangent.jet(d, nuga.calculus.Geodesics.distanceRates(x, y, d));
        end

        function c = slerp(a, b, t)
            %SLERP The blade at the fraction t of the geodesic from this blade to b. t can be a ScalarJet.
            b = a.constant(b);
            [v, dt] = nuga.calculus.Tangent.split(t, a.DirectionCount);
            value = a.Value.slerp(b.Value, v);
            if v < 0 || v > 1   % the method for blades returns one of the ends
                if v < 0, c = a; else, c = b; end
                if c.Grade > 0, c = c.rebase(value); end
                return;
            end
            [rho, N] = nuga.calculus.Geodesics.slerpRates(a, b, v, dt, value);
            c = nuga.calculus.SubspaceTangent(value, rho, N);
        end

        function c = getKarcherMean(a, others, maxIterations)
            %GETKARCHERMEAN The mean of this blade and the blades of the cell array others.
            if nargin < 3, maxIterations = 30; end
            list = [{a}, reshape(cellfun(@(b) a.constant(b), others, 'UniformOutput', false), 1, [])];
            values = cellfun(@(b) b.Value, list, 'UniformOutput', false);
            value = a.Value.getKarcherMean(values, maxIterations);
            [rho, N] = nuga.calculus.Geodesics.karcherMeanRates(list, value);
            c = nuga.calculus.SubspaceTangent(value, rho, N);
        end
    end

    methods (Static)
        function a = fromVectors(vectors, weight)
            %FROMVECTORS fromVectors({x1, x2, ...}, w) is the blade w x1 ^ x2 ^ ... At least one vector is a VectorTangent.
            if nargin < 2, weight = 1; end
            i = find(cellfun(@(v) isa(v, 'nuga.calculus.VectorTangent'), vectors), 1);
            if isempty(i), error('nuga:ValueError', 'At least one vector must be a VectorTangent.'); end
            lead = vectors{i};
            k = numel(vectors); n = numel(lead.Value); p = lead.DirectionCount;
            A = zeros(n, k); dA = zeros(n, k, p);
            for i = 1:k
                x = lead.constant(vectors{i});
                A(:, i) = x.Value;
                dA(:, i, :) = reshape(x.Rates, n, 1, p);
            end
            [w, dw] = nuga.calculus.Tangent.split(weight, p);
            space = lead.Space;
            a = nuga.calculus.SubspaceTangent.fromFrame(space.subspace(A, w), w, A, dA, nuga.calculus.SubspaceTangent.relative(w, dw));
        end

        function a = scalar(space, x)
            %SCALAR A ScalarJet as a blade of grade 0.
            v = x.Value; d = x.Coefficients(2:end);
            a = nuga.calculus.SubspaceTangent(space.scalar(v), nuga.calculus.SubspaceTangent.relative(v, d), zeros(space.Dimensions, 0, numel(d)));
        end
    end

    methods (Hidden)
        function b = with(a, value, rho)
            %WITH A blade with the same basis.
            b = a;
            b.Value = value;
            b.WeightRates = rho;
        end

        function b = rebase(a, value)
            %REBASE The same rates for the same blade with a different orthonormal basis.
            turn = a.Value.BasisMatrix.' * value.BasisMatrix;
            b = nuga.calculus.SubspaceTangent(value, a.WeightRates, nuga.calculus.MatrixFunctions.pages(@(n) n * turn, a.BasisRates));
        end

        function c = zeroScalar(a)
            %ZEROSCALAR The number zero as a blade.
            space = a.Space;
            c = a.constant(space.scalarZero());
        end

        function [K, dK] = crossGram(a, b)
            %CROSSGRAM K = Q_A' M Q_B and its rates.
            M = a.Space.getMetricMatrix();
            Qa = a.Value.BasisMatrix; Mb = M * b.Value.BasisMatrix;
            K = Qa.' * Mb;
            dK = nuga.calculus.MatrixFunctions.pages(@(x, y) x.' * Mb + Qa.' * (M * y), a.BasisRates, b.BasisRates);
        end

        function [Q, N, rho] = metricImage(a)
            %METRICIMAGE The basis, its rates and the rates of the weight of the image under the metric matrix.
            if nuga.calculus.Tangent.isFlat(a.Space) || a.Grade == 0
                Q = a.Value.BasisMatrix; N = a.BasisRates; rho = a.WeightRates;
                return;
            end
            space = a.Space;
            M = space.getMetricMatrix();
            F = M * a.Value.BasisMatrix; w = a.Value.Weight;
            t = nuga.calculus.SubspaceTangent.fromFrame(space.subspace(F, w), w, F, ...
                nuga.calculus.MatrixFunctions.pages(@(n) M * n, a.BasisRates), a.WeightRates);
            Q = t.Value.BasisMatrix; N = t.BasisRates; rho = t.WeightRates;
        end

        function [Y, dY] = projectColumns(a, X, dX)
            %PROJECTCOLUMNS The metric projection of the columns of X and its rates.
            Q = a.Value.BasisMatrix;
            P = @nuga.calculus.MatrixFunctions.pages;
            [n, k] = size(Q);
            if k == 0, Y = zeros(size(X)); dY = zeros(size(dX)); return; end
            if k == n, Y = X; dY = dX; return; end
            if nuga.calculus.Tangent.isFlat(a.Space)
                C = Q.' * X; Y = Q * C;
                dY = P(@(dq, d) dq * C + Q * (dq.' * (X - Y) + Q.' * d), a.BasisRates, dX);
                return;
            end
            M = a.Space.getMetricMatrix();
            Mq = M * Q;
            G = Q.' * Mq;
            dG = P(@(dq) Mq.' * dq + dq.' * Mq, a.BasisRates);
            limit = a.Space.Tolerances.Rank * max(max(abs(M(:))), max(abs(G(:))));
            [pinvG, dP, Z] = nuga.calculus.SubspaceTangent.pinvRates(0.5 * (G + G.'), dG, limit);
            if ~isempty(Z)
                a.checkNullPart(M, Mq, dG, Z);
                Mx = Mq.' * X; C = pinvG * Mx; Y = Q * C;
                dY = P(@(dq, dp, d) dq * C + Q * (dp * Mx + pinvG * (dq.' * (M * X) + Mq.' * d)), a.BasisRates, dP, dX);
                return;
            end
            % With an orthonormal basis W of the image M Q the projection is Q (W'Q)^-1 W'. The condition number of W'Q is
            % smaller than that of the Gram matrix Q'M Q.
            [W, dW] = a.metricImage();
            K = inv(W.' * Q);
            C = K * (W.' * X); Y = Q * C;
            dY = P(@(dq, dw, d) dq * C + Q * (K * (dw.' * (X - Y) + W.' * (d - dq * C))), a.BasisRates, dW, dX);
        end

        function checkNullPart(a, M, Mq, dG, Z)
            %CHECKNULLPART The rates must keep the null directions of a null blade.
            solver = pinv(Mq, 1e-12 * norm(Mq));
            limit = a.COMPATIBILITY * max(abs(M(:))) * nuga.calculus.Tangent.largest(a.BasisRates);
            for i = 1:a.DirectionCount
                moved = M * a.BasisRates(:, :, i) * Z;
                rest = moved - Mq * (solver * moved);
                if nuga.calculus.Tangent.largest(rest, Z.' * dG(:, :, i) * Z) > limit
                    error('nuga:ValueError', 'The projection onto a null blade has no derivative in a direction that leaves the null blades.');
                end
            end
        end

        function c = mapBasis(a, b, value, inside, outside)
            %MAPBASIS The image of the blade b under inside P + outside 1 for the projection P onto this blade.
            Q = b.Value.BasisMatrix;
            [Y, dY] = a.projectColumns(Q, b.BasisRates);
            c = nuga.calculus.SubspaceTangent.fromFrame(value, b.Value.Weight, inside * Y + outside * Q, ...
                inside * dY + outside * b.BasisRates, b.WeightRates);
        end

        function b = subtractNormal(a, v, factor, value)
            %SUBTRACTNORMAL The image of the blade under x - factor (x . v / v . v) v.
            len = norm(v.Value);
            x = v.Value / len;
            M = a.Space.getMetricMatrix(); Q = a.Value.BasisMatrix;
            Mx = M * x;
            square = x.' * Mx;
            c = Q.' * Mx / square;
            dA = zeros(size(a.BasisRates));
            for k = 1:a.DirectionCount
                dx = v.Rates(:, k) / len;
                dc = (Q.' * (M * dx) + a.BasisRates(:, :, k).' * Mx - 2 * (dx.' * Mx) * c) / square;
                dA(:, :, k) = a.BasisRates(:, :, k) - factor * (dx * c.' + x * dc.');
            end
            b = nuga.calculus.SubspaceTangent.fromFrame(value, a.Value.Weight, Q - factor * x * c.', dA, a.WeightRates);
        end
    end

    methods (Static, Hidden)
        function [a, b] = blades(a, b)
            %BLADES Both operands as SubspaceTangents. A numeric vector counts as a blade of grade 1.
            if isa(a, 'nuga.calculus.VectorTangent'), a = a.toSubspace(); end
            if isa(b, 'nuga.calculus.VectorTangent'), b = b.toSubspace(); end
            [a, b] = nuga.calculus.Tangent.pair(a, b);
            if isa(a, 'nuga.calculus.VectorTangent'), a = a.toSubspace(); end
            if isa(b, 'nuga.calculus.VectorTangent'), b = b.toSubspace(); end
        end

        function s = reverseSign(k), s = (-1) ^ (k * (k - 1) / 2); end

        function r = relative(w, dw)
            %RELATIVE dw / w.
            if w ~= 0, r = dw / w; return; end
            if any(dw), error('nuga:ValueError', 'The derivative of a zero blade has no factored form.'); end
            r = zeros(size(dw));
        end

        function require(value, k)
            %REQUIRE Check that a result has the grade k and is not zero.
            if value.Grade ~= k || value.Weight == 0
                error('nuga:ValueError', 'The result is the zero blade, where the direction of the subspace has no derivative.');
            end
        end

        function t = fromFrame(value, c, A, dA, rho)
            %FROMFRAME The rates of c a_1 ^ ... ^ a_k from the rates dA of the columns and the relative rates rho of c.
            %   N and rho are relative to the weight w of the blade. For nearly dependent columns w has a large relative error, so
            %   the adjugate is divided by the stored weight instead of a new determinant. This keeps w N and w rho accurate.
            nuga.calculus.SubspaceTangent.require(value, size(A, 2));
            Q = value.BasisMatrix;
            % The columns of X = dA (Q'A)^-1 are the rates of the columns of Q, up to a constant change of basis. The columns are
            % scaled to length 1, so that the products of their lengths cannot overflow.
            lengths = sqrt(sum(A .^ 2, 1));
            [J, d] = nuga.calculus.MatrixFunctions.adjugateAndDeterminant((Q.' * A) ./ lengths);
            factor = prod(lengths) * c / value.Weight;
            solver = J .* (factor ./ lengths.');
            X = nuga.calculus.MatrixFunctions.pages(@(x) x * solver, dA);
            t = nuga.calculus.SubspaceTangent(value, rho * (d * factor) + nuga.calculus.MatrixFunctions.numbers(@(x) sum(sum(Q .* x)), X), ...
                nuga.calculus.MatrixFunctions.pages(@(x) x - Q * (Q.' * x), X));
        end

        function c = contraction(a, b, value)
            %CONTRACTION The rates of the contraction of the blade b by the blade a from the left or the right.
            ka = a.Grade; kb = b.Grade;
            rho = a.WeightRates + b.WeightRates;
            if ka > kb
                c = a.constant(value);
            elseif ka == 0
                c = b.with(value, rho);
            elseif ka == kb
                c = nuga.calculus.SubspaceTangent.scalar(a.Space, a.innerProduct(b));
            else
                nuga.calculus.SubspaceTangent.require(value, kb - ka);
                [K, dK] = a.crossGram(b);
                P = pinv(K); Q = b.Value.BasisMatrix;
                Y = Q.' * value.BasisMatrix;
                rho = rho + nuga.calculus.MatrixFunctions.numbers(@(d) nuga.calculus.MatrixFunctions.traceOfProduct(P, d), dK);
                c = nuga.calculus.SubspaceTangent(value, rho, nuga.calculus.MatrixFunctions.pages( ...
                    @(n, d) n * Y - Q * (P * (d * Y)), b.BasisRates, dK));
            end
        end

        function t = hodge(value, Q, N, rho)
            %HODGE The Euclidean complement of the blade with the basis Q and the basis rates N.
            R = value.BasisMatrix;
            t = nuga.calculus.SubspaceTangent(value, rho, nuga.calculus.MatrixFunctions.pages(@(n) -Q * (n.' * R), N));
        end

        function [P, dP, Z] = pinvRates(G, dG, tolerance)
            %PINVRATES The pseudo-inverse of a symmetric matrix, its rates for a constant rank, and a basis of the null space.
            [V, D] = eig(G);
            w = diag(D).';
            keep = abs(w) > tolerance;
            P = (V(:, keep) ./ w(keep)) * V(:, keep).';
            Z = V(:, ~keep);
            E = Z * Z.';
            dP = nuga.calculus.MatrixFunctions.pages(@(d) -P * d * P + P * P * d * E + E * d * P * P, dG);
        end

        function c = combine(a, b, s)
            %COMBINE The rates of a + s b.
            if s > 0, value = a.Value + b.Value; else, value = a.Value - b.Value; end
            if a.Value.Weight == 0, if s > 0, c = b; else, c = -b; end; return; end
            if b.Value.Weight == 0, c = a; return; end
            k = a.Grade; n = a.Space.Dimensions;
            nuga.calculus.SubspaceTangent.require(value, k);
            if k == 1
                v = a.toVector() + b.toVector() * s;
                c = nuga.calculus.SubspaceTangent.fromFrame(value, 1, v.Value, reshape(v.Rates, n, 1, []), zeros(1, a.DirectionCount));
                return;
            elseif k == n - 1
                ha = a.hodgeDual(); hb = b.hodgeDual();
                v = ha.toVector() + hb.toVector() * s;
                l = v.toSubspace();
                c = nuga.calculus.SubspaceTangent.hodge(value, l.Value.BasisMatrix, l.BasisRates, l.WeightRates);
                return;
            end
            Q = value.BasisMatrix;
            Ta = a.Value.BasisMatrix.' * Q; Tb = b.Value.BasisMatrix.' * Q;
            Na = nuga.calculus.MatrixFunctions.pages(@(x) x * Ta, a.BasisRates);
            Nb = nuga.calculus.MatrixFunctions.pages(@(x) x * Tb, b.BasisRates);
            L = @nuga.calculus.Tangent.largest;
            if k > 0 && k < n && L(Na - Nb) > a.COMPATIBILITY * L(a.BasisRates, b.BasisRates)
                error('nuga:ValueError', 'The sum does not stay a blade, because the two spans move apart.');
            end
            wa = a.Value.Weight * sign(det(Ta)); wb = s * b.Value.Weight * sign(det(Tb));
            c = nuga.calculus.SubspaceTangent(value, (wa * a.WeightRates + wb * b.WeightRates) / value.Weight, Na);
        end

        function N = spanRates(Q, bases, rates)
            %SPANRATES The rates of an orthonormal basis Q of the span of several subspaces with the given bases and rates.
            A = [bases{:}];
            F = Q.' * A;
            solver = pinv(F);
            limit = nuga.calculus.Tangent.COMPATIBILITY * nuga.calculus.Tangent.largest(rates{:});
            N = nuga.calculus.MatrixFunctions.pages(@one, [rates{:}]);
            function n = one(d)
                d = d - Q * (Q.' * d);
                n = d * solver;
                if nuga.calculus.Tangent.largest(n * F - d) > limit
                    error('nuga:ValueError', 'The dimension of the join or the meet changes in this direction, so it has no derivative.');
                end
            end
        end

        function [x, y] = euclideanPair(a, b)
            %EUCLIDEANPAIR Both blades in coordinates with the metric 1 or -1.
            x = a; y = b;
            space = a.Space;
            if nuga.calculus.Tangent.isFlat(space), return; end
            if ~space.IsDefinite
                error('nuga:ValueError', 'The derivatives of principal angles are available for definite metrics only.');
            end
            M = space.getMetricMatrix();
            if ~space.IsPositiveDefinite, M = -M; end
            R = chol(M);
            x = nuga.calculus.SubspaceTangent.euclideanImage(a, R);
            y = nuga.calculus.SubspaceTangent.euclideanImage(b, R);
        end

        function t = euclideanImage(a, R)
            %EUCLIDEANIMAGE The blade in the coordinates R x, where the metric is Euclidean.
            F = R * a.Value.BasisMatrix;
            space = a.Space;
            t = nuga.calculus.SubspaceTangent.fromFrame(space.subspace(F, 1), 1, F, ...
                nuga.calculus.MatrixFunctions.pages(@(n) R * n, a.BasisRates), zeros(1, a.DirectionCount));
        end
    end
end
