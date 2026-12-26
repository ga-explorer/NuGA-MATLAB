classdef StabilityMargin
    %STABILITYMARGIN The unbalance margin of any state matrix, computed for each mode of its symmetry.
    %   s = nuga.symmetry.StabilityMargin(A)
    %   s = nuga.symmetry.StabilityMargin(A, group, 'IsDiscrete', false, 'Tolerance', 1e-9)
    %     s.Margin                   x' = (A + D) x is stable for every D with norm(D) below the margin, balanced or not
    %     s.EigenvalueMargin         the distance of the eigenvalues from the boundary of the stability region
    %     s.IsStable                 true if the margin is positive
    %     s.Modes                    struct array with the fields Mode, Margin, Frequency and EigenvalueMargin
    %     s.Worst                    the element of Modes with the smallest margin
    %     s.certifies(D)             true if norm(D) is below the margin
    %     s.smallestPerturbation()   a complex matrix D of the size of the margin that makes the system unstable
    %
    %   For real perturbations the true margin can be larger. If A is normal, the result is the one of
    %   nuga.symmetry.BalancedStability (Theorem 21). If not, the distance of the eigenvalues from the boundary is too large. group
    %   must commute with A. For [], the matrix is one block. For a discrete system, x' is the next state.
    %
    %   Example
    %     s = nuga.symmetry.StabilityMargin([-1 5; 0 -1]);
    %     s.Margin, s.EigenvalueMargin
    %
    %   See also nuga.symmetry.BalancedStability, nuga.symmetry.StateSpaceModel.

    properties (SetAccess = private)
        Matrix
        IsDiscrete = false
        Modes
    end

    properties (Dependent)
        IsStable
        Worst
        Margin
        EigenvalueMargin
    end

    methods
        function obj = StabilityMargin(A, group, varargin)
            %STABILITYMARGIN StabilityMargin(A, group, ...).
            if nargin == 0, return; end
            if nargin < 2, group = []; end
            o = nuga.filtering.Support.options(struct('IsDiscrete', false, 'Tolerance', 1e-9), varargin);
            if ~any(imag(A(:))), A = real(A); end
            obj.Matrix = A;
            obj.IsDiscrete = o.IsDiscrete;
            if isempty(group)
                obj.Modes = obj.test([], A);
                return;
            end
            if ~isreal(A), error('nuga:ValueError', 'A matrix with a symmetry group must be real.'); end
            modes = nuga.symmetry.ModeDecomposition.of(group);
            blocks = modes.blocks(A);
            if max(max(abs(A - modes.operator(blocks)))) > o.Tolerance * max(abs(A(:)))
                error('nuga:ValueError', 'The matrix does not commute with the group.');
            end
            list = cell(1, numel(blocks));
            for k = 1:numel(blocks), list{k} = obj.test(modes.Modes{k}, blocks{k}); end
            obj.Modes = [list{:}];
        end

        function tf = get.IsStable(obj), tf = all([obj.Modes.Margin] > 0); end
        function m = get.Worst(obj), [~, k] = min([obj.Modes.Margin]); m = obj.Modes(k); end
        function m = get.Margin(obj), m = min([obj.Modes.Margin]); end
        function m = get.EigenvalueMargin(obj), m = min([obj.Modes.EigenvalueMargin]); end

        function tf = certifies(obj, perturbation)
            %CERTIFIES True if the 2-norm of the perturbation is below the margin.
            tf = norm(perturbation) < obj.Margin;
        end

        function D = smallestPerturbation(obj)
            %SMALLESTPERTURBATION A complex matrix D with norm(D) = Margin for which A + D has an eigenvalue on the boundary.
            w = obj.Worst.Frequency;
            z = 1i * w;
            if obj.IsDiscrete, z = exp(1i * w); end
            [U, S, V] = svd(z * eye(size(obj.Matrix)) - obj.Matrix);
            D = S(end, end) * U(:, end) * V(:, end)';
        end
    end

    methods (Access = private)
        function r = test(obj, mode, A)
            %TEST The margin of one block.
            I = eye(size(A)); n = size(A, 1);
            poles = eig(A);
            if obj.IsDiscrete, distances = 1 - abs(poles); frequencies = angle(poles);
            else, distances = -real(poles); frequencies = imag(poles);
            end
            [distance, k] = min(distances);
            r = struct('Mode', mode, 'Margin', 0, 'Frequency', frequencies(k), 'EigenvalueMargin', distance);
            if distance <= 0, return; end
            f = @(z) min(svd(z * I - A));
            if obj.IsDiscrete
                O = zeros(n);
                [r.Margin, r.Frequency] = nuga.symmetry.StateSpaceModel.minimumOnCircle(f, @(level, start) ...
                    nuga.symmetry.StateSpaceModel.pencilRoots([I, O; level * I, A'], [A, level * I; O, I], start), ...
                    [2 * pi * (0:2 * n + 2).' / (2 * n + 3); frequencies]);
                return;
            end
            % On the imaginary axis, the crossings are the imaginary eigenvalues of a Hamiltonian matrix.
            w = [frequencies; 0];
            [best, k] = min(arrayfun(@(x) f(1i * x), w));
            r.Frequency = w(k);
            for i = 1:50
                w = sort(imag(eig([A, best * I; -best * I, -A'])));
                w = [w; 0.5 * (w(2:end) + w(1:end - 1))]; %#ok<AGROW>
                [value, k] = min(arrayfun(@(x) f(1i * x), w));
                gain = best - value;
                if gain > 0, best = value; r.Frequency = w(k); end
                if gain <= 1e-14 * best, break; end
            end
            r.Margin = best;
        end
    end
end
