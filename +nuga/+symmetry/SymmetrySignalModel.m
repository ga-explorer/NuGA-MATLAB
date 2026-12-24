classdef SymmetrySignalModel
    %SYMMETRYSIGNALMODEL A signal model (signals, shifts, filters) given by one choice of symmetry.
    %   m = nuga.symmetry.SymmetrySignalModel(group, T, N) for N x T signals. The shifts are the
    %   generators of the group, and the filters are the operators on x(:) that commute with it.
    %   m = nuga.symmetry.SymmetrySignalModel.cyclicPeriodic(N, T) is the model of balanced
    %   periodic polyphase signals. Its Fourier transform is nuga.symmetry.Transforms.jointDft.
    %
    %     m.isFilter(A, tol)     true if A commutes with the symmetry
    %     m.nearestFilter(A)     best approximation of A among the filters
    %     m.rho(A)               relative distance of A from the filters
    %     m.randomFilter(rng)
    %
    %   See also nuga.symmetry.OperatorClass, nuga.symmetry.ConvolutionOperator.

    properties (SetAccess = private)
        Symmetry        % the nuga.symmetry.SymmetryGroup
        Period          % T
        Channels        % N
        Filters         % the nuga.symmetry.OperatorClass
    end

    methods
        function obj = SymmetrySignalModel(symmetry, period, channels)
            %SYMMETRYSIGNALMODEL SymmetrySignalModel(symmetry, period, channels).
            if symmetry.Dimension ~= period * channels
                error('nuga:ValueError', 'The symmetry must act on the signal space of dimension N * T.');
            end
            obj.Symmetry = symmetry;
            obj.Period = period;
            obj.Channels = channels;
            obj.Filters = nuga.symmetry.OperatorClass(symmetry);
        end

        function tf = isFilter(obj, A, tolerance)
            %ISFILTER True if A commutes with the symmetry.
            if nargin < 3, tolerance = 1e-10; end
            tf = obj.Filters.contains(A, tolerance);
        end

        function P = nearestFilter(obj, A)
            %NEARESTFILTER The best approximation of A among the filters.
            P = obj.Symmetry.average(A);
        end

        function r = rho(obj, A)
            %RHO The relative distance of A from the filters.
            r = nuga.symmetry.Operators.rho(A, obj.Symmetry);
        end

        function A = randomFilter(obj, rng)
            %RANDOMFILTER A random operator that commutes with the symmetry.
            if nargin < 2, rng = []; end
            A = obj.Filters.random(rng);
        end
    end

    methods (Static)
        function m = cyclicPeriodic(channels, period)
            %CYCLICPERIODIC The model of the cyclic phase shifts and the time shifts.
            group = nuga.symmetry.Groups.channelAndTime(nuga.symmetry.Groups.cyclicChannelShift(channels), period);
            m = nuga.symmetry.SymmetrySignalModel(group, period, channels);
        end
    end
end
